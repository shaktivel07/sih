import os
import time
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from utils import GeoKrishi

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.form.get('message', '')
    image_file = request.files.get('image')
    phone = request.form.get("phone")
    location = request.form.get("location")
    language = request.form.get("language")
    
    ai = GeoKrishi(str(phone))
    
    time.sleep(2.5)

    bot_response_text = ""
    
    if user_message and image_file:
        if allowed_file(image_file.filename):
            filename = secure_filename(image_file.filename)
            image_save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image_file.save(image_save_path)
            bot_response_text = f"'{user_message}' and image is in path '{image_save_path}'. analyse for any pests/disease."
        else:
            bot_response_text = "Sorry, that image format isn't supported. Please use png, jpg, jpeg, or gif."

    elif user_message:
        bot_response_text = f"{user_message}"

    elif image_file:
        if allowed_file(image_file.filename):
            filename = secure_filename(image_file.filename)
            image_save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image_file.save(image_save_path)
            bot_response_text = f"image is in path '{image_save_path}'. analyse for any pests/disease."
        else:
            bot_response_text = "It seems you've uploaded an unsupported file type. Please try a png, jpg, jpeg, or gif."
            
    else:
        bot_response_text = "I'm sorry, I didn't receive a message or an image. Please try again."

    bot_response_text += " <User location: (lat, lon) : {}>, <responseLanguage: {}>".format(location, language)

    return jsonify({'response': ai.processQuery(bot_response_text)})

if __name__ == '__main__':
    app.run(debug=True)
