from flask import Flask
import subprocess

app = Flask(__name__)


@app.route("/")
def home():
    return open("index.html").read()


@app.route("/start")
def start():
    subprocess.Popen(["python", "main.py"])
    return "Body Detection Started"


app.run()