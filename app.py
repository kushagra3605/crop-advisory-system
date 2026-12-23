from flask import Flask, render_template, request, jsonify, session
import numpy as np
import requests
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
import base64
from datetime import datetime
from groq import Groq

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for sessions

# Load Soil Model
model = load_model("soil_model.h5")
soil_classes = [
    "Black Soil",
    "Cinder Soil",
    "Laterite Soil",
    "Peat Soil",
    "Yellow Soil",
]


# API Keys / clients
WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "YOUR_OPENWEATHER_API_KEY")

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))



def predict_soil(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = np.expand_dims(image.img_to_array(img)/255.0, axis=0)
    prediction = model.predict(img_array)
    return soil_classes[np.argmax(prediction)]

def get_weather(city):
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
    response = requests.get(url)
    data = response.json()

    # Handle invalid city or API error
    if "main" not in data:
        return {
            "temperature": "N/A",
            "humidity": "N/A",
            "condition": "N/A"
        }

    return {
        "temperature": data["main"]["temp"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["main"]
    }


def generate_advice(soil, season, location, weather):
    prompt = f"""
    You are an agriculture expert.

    Soil Type: {soil}
    Season: {season}
    Location: {location}

    Weather:
    Temperature: {weather['temperature']} °C
    Humidity: {weather['humidity']} %
    Condition: {weather['condition']}

    Suggest:
    1. Suitable crops
    2. Water requirement
    3. Weather precautions
    4. Sustainable farming tips

    Use simple language.
    """

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


def answer_crop_question(question, image_base64=None, conversation_history=None):
    """Answer general crop-related questions using Groq LLaMA models.

    Note: current Groq chat API here is text-only; the optional `image_base64`
    is accepted for future use but not sent to the model.
    """
    system_prompt = (
        "You are an expert agriculture advisor and crop consultant. "
        "Provide helpful, accurate, and practical advice about crops, farming, "
        "soil management, pest control, irrigation, organic farming, and "
        "agricultural best practices. Answer in a clear, friendly, and "
        "informative manner. If the user mentions an image, reason about it "
        "based on their description, but do not claim to literally see it."
    )

    messages = [{"role": "system", "content": system_prompt}]

    # Rebuild a compact text-only conversation history for Groq
    if conversation_history:
        for msg in conversation_history:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": question})

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
    )
    return response.choices[0].message.content

@app.route("/", methods=["GET", "POST"])
def index():
    # Initialize conversation history in session
    if "conversation_history" not in session:
        session["conversation_history"] = []
    
    soil = ""
    advice = ""
    season = ""
    location = ""

    if request.method == "POST":
        # Handle soil analysis form submission
        if "soil_image" in request.files and request.files["soil_image"].filename:
            img = request.files["soil_image"]
            season = request.form.get("season", "")
            location = request.form.get("location", "")

            if img and season and location:
                img_path = "static/soil.jpg"
                img.save(img_path)

                soil = predict_soil(img_path)
                weather = get_weather(location)
                advice = generate_advice(soil, season, location, weather)

    # Get conversation history for display
    conversation_history = session.get("conversation_history", [])
    
    return render_template("index.html", 
                         soil=soil, 
                         advice=advice, 
                         season=season, 
                         location=location,
                         conversation_history=conversation_history)

@app.route("/ask", methods=["POST"])
def ask():
    """Endpoint for questions with optional image support"""
    # Initialize conversation history in session
    if "conversation_history" not in session:
        session["conversation_history"] = []
    
    data = request.json
    question = data.get("question", "").strip()
    image_base64 = data.get("image", None)  # Base64 encoded image
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
    
    try:
        # Get conversation history from session
        conversation_history = session.get("conversation_history", [])
        
        # Limit history to last 10 messages to avoid token limits
        if len(conversation_history) > 10:
            conversation_history = conversation_history[-10:]
        
        # Get answer
        answer = answer_crop_question(question, image_base64, conversation_history)
        
        # Store in conversation history
        user_msg = {
            "role": "user",
            "content": question,
            "timestamp": datetime.now().isoformat(),
            "has_image": bool(image_base64)
        }
        if image_base64:
            user_msg["image_data"] = image_base64
        
        conversation_history.append(user_msg)
        conversation_history.append({
            "role": "assistant",
            "content": answer,
            "timestamp": datetime.now().isoformat()
        })
        
        # Update session
        session["conversation_history"] = conversation_history
        session.modified = True
        
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/clear", methods=["GET"])
def clear_history():
    """Clear conversation history"""
    session["conversation_history"] = []
    session.modified = True
    return render_template("index.html", 
                         soil="", 
                         advice="", 
                         season="", 
                         location="",
                         conversation_history=[])

if __name__ == "__main__":
    app.run(debug=True)
