from flask import Flask

app = Flask(__name__)

"""@app.route('/')
def a():
    return "<a href=\"/Data\">go here</a>""""

@app.route("/Data")
def test():
    return "piss"

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=80)