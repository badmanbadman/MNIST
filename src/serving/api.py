# API服务

from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    """预测接口"""
    data = request.get_json()
    # TODO: 实现预测逻辑
    return jsonify({"prediction": "result"})

if __name__ == "__main__":
    app.run(debug=True)