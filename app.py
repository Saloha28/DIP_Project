
from flask import Flask, render_template, request, jsonify, url_for
from livereload import Server
from PIL import Image
import numpy as np
import os
import uuid

import filters


app = Flask(__name__)

os.makedirs("static/results", exist_ok=True)


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process_image():

    try:

        uploaded_file = request.files.get("image")

        selected_filter = request.form.get("filter")

        if not uploaded_file:
            return jsonify({"error": "Please upload an image"})

        image = Image.open(uploaded_file).convert("RGB")

        image_array = np.array(image)

        bias = int(request.form.get("bias", 0))
        threshold = int(request.form.get("threshold", 128))
        gamma = float(request.form.get("gamma", 1))
        size = int(request.form.get("size", 3))
        cutoff = float(request.form.get("cutoff", 30))
        amount = float(request.form.get("noise", 25))

        size = max(3, min(9, size))

        if size % 2 == 0:
            size += 1

        if selected_filter == "grayscale":
            result = filters.rgb_to_gray(image_array)

        elif selected_filter == "binary":
            result = filters.thresholding(image_array, threshold)

        elif selected_filter == "brightness":
            result = filters.brightness_adjustment(image_array, bias)

        elif selected_filter == "contrast":
            result = filters.contrast_stretching(image_array)

        elif selected_filter == "histogram":
            result = filters.histogram_equalization(image_array)

        elif selected_filter == "gamma":
            result = filters.gamma_correction(image_array, gamma)

        elif selected_filter == "noise":
            result = filters.add_noise(image_array, amount)

        elif selected_filter == "median":
            result = filters.median_filter(image_array, size)

        elif selected_filter == "average":
            result = filters.average_filter(image_array, size)

        elif selected_filter == "gaussian":
            result = filters.gaussian_filter(image_array, size)

        elif selected_filter == "butterworth_low":
            result = filters.butterworth_low_pass(image_array, cutoff)

        elif selected_filter == "sobel":
            result = filters.sobel_filter(image_array)

        elif selected_filter == "laplacian":
            result = filters.laplacian_filter(image_array)

        elif selected_filter == "ideal_low":
            result = filters.ideal_low_pass(image_array, cutoff)

        elif selected_filter == "ideal_high":
            result = filters.ideal_high_pass(image_array, cutoff)

        elif selected_filter == "gaussian_low":
            result = filters.gaussian_low_pass(image_array, cutoff)

        elif selected_filter == "gaussian_high":
            result = filters.gaussian_high_pass(image_array, cutoff)

        elif selected_filter == "butterworth_high":
            result = filters.butterworth_high_pass(image_array, cutoff)

        elif selected_filter == "sharpen":
            result = filters.butterworth_sharpen(image_array, cutoff)

        elif selected_filter == "segmentation":
            result = filters.edge_segmentation(image_array, threshold)

        elif selected_filter == "hole_filling":
            result = filters.hole_filling(image_array)

        elif selected_filter == "knn":
            result = filters.knn_color_segmentation(image_array)

        else:
            return jsonify({"error": "Please select a valid filter"})

        result_image = Image.fromarray(result)

        filename = str(uuid.uuid4()) + ".png"

        result_path = os.path.join("static", "results", filename)

        result_image.save(result_path)

        return jsonify({
            "success": True,
            "result_url": url_for(
                "static",
                filename="results/" + filename
            )
        })

    except Exception as error:

        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":

    server = Server(app.wsgi_app)

    server.watch("templates/")
    server.watch("static/")

    server.serve(port=5000)
