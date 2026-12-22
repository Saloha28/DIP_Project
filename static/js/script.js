
let imageInput = document.getElementById("imageInput");

let originalPreview = document.getElementById("originalPreview");

let processedPreview = document.getElementById("processedPreview");

let originalMessage = document.getElementById("originalMessage");

let resultMessage = document.getElementById("resultMessage");

let filterSelect = document.getElementById("filterSelect");

let applyButton = document.getElementById("applyButton");

let downloadButton = document.getElementById("downloadButton");

let statusMessage = document.getElementById("statusMessage");

let resultURL = "";


// Controls

let controls = {

    brightness: document.getElementById("brightnessControl"),

    threshold: document.getElementById("thresholdControl"),

    gamma: document.getElementById("gammaControl"),

    size: document.getElementById("sizeControl"),

    cutoff: document.getElementById("cutoffControl"),

    noise: document.getElementById("noiseControl")

};


// Sliders

let brightnessSlider = document.getElementById("brightnessSlider");

let thresholdSlider = document.getElementById("thresholdSlider");

let gammaSlider = document.getElementById("gammaSlider");

let sizeSlider = document.getElementById("sizeSlider");

let cutoffSlider = document.getElementById("cutoffSlider");

let noiseSlider = document.getElementById("noiseSlider");


// Show Slider Values

function updateSliderValues() {

    document.getElementById("brightnessValue").innerText = brightnessSlider.value;

    document.getElementById("thresholdValue").innerText = thresholdSlider.value;

    document.getElementById("gammaValue").innerText = gammaSlider.value;

    document.getElementById("sizeValue").innerText = sizeSlider.value;

    document.getElementById("cutoffValue").innerText = cutoffSlider.value;

    document.getElementById("noiseValue").innerText = noiseSlider.value;

}


brightnessSlider.addEventListener("input", updateSliderValues);
thresholdSlider.addEventListener("input", updateSliderValues);
gammaSlider.addEventListener("input", updateSliderValues);
sizeSlider.addEventListener("input", updateSliderValues);
cutoffSlider.addEventListener("input", updateSliderValues);
noiseSlider.addEventListener("input", updateSliderValues);


// Show Original Image

imageInput.addEventListener("change", function() {

    let file = imageInput.files[0];

    if (!file) {
        return;
    }

    let imageURL = URL.createObjectURL(file);

    originalPreview.src = imageURL;

    originalPreview.hidden = false;

    originalMessage.hidden = true;

    processedPreview.hidden = true;

    resultMessage.hidden = false;

    resultMessage.innerText = "Your result will appear here";

    downloadButton.disabled = true;

    resultURL = "";

    statusMessage.innerText = "Image uploaded successfully";

});


// Show Correct Controls

filterSelect.addEventListener("change", function() {

    for (let name in controls) {

        controls[name].hidden = true;

    }

    let selected = filterSelect.value;

    if (selected === "brightness") {
        controls.brightness.hidden = false;
    }

    if (selected === "binary" || selected === "segmentation") {
        controls.threshold.hidden = false;
    }

    if (selected === "gamma") {
        controls.gamma.hidden = false;
    }

    if (
        selected === "median" ||
        selected === "average" ||
        selected === "gaussian"
    ) {
        controls.size.hidden = false;
    }

    if (
        selected === "ideal_low" ||
        selected === "ideal_high" ||
        selected === "gaussian_low" ||
        selected === "gaussian_high" ||
        selected === "butterworth_low" ||
        selected === "butterworth_high" ||
        selected === "sharpen"
    ) {
        controls.cutoff.hidden = false;
    }

    if (selected === "noise") {
        controls.noise.hidden = false;
    }

});


// Apply Filter

applyButton.addEventListener("click", function() {

    let file = imageInput.files[0];

    let selectedFilter = filterSelect.value;

    if (!file) {

        alert("Please upload an image first");

        return;

    }

    if (!selectedFilter) {

        alert("Please select a filter");

        return;

    }

    let formData = new FormData();

    formData.append("image", file);

    formData.append("filter", selectedFilter);

    formData.append("bias", brightnessSlider.value);

    formData.append("threshold", thresholdSlider.value);

    formData.append("gamma", gammaSlider.value);

    formData.append("size", sizeSlider.value);

    formData.append("cutoff", cutoffSlider.value);

    formData.append("noise", noiseSlider.value);


    applyButton.disabled = true;

    downloadButton.disabled = true;

    applyButton.innerText = "Processing...";

    statusMessage.innerText = "Please wait while processing";


    fetch("/process", {

        method: "POST",

        body: formData

    })

    .then(function(response) {

        return response.json();

    })

    .then(function(data) {

        if (data.error) {

            throw new Error(data.error);

        }

        resultURL = data.result_url;

        processedPreview.src = resultURL + "?t=" + new Date().getTime();

        processedPreview.hidden = false;

        resultMessage.hidden = true;

        downloadButton.disabled = false;

        statusMessage.innerText = "Processing completed successfully";

    })

    .catch(function(error) {

        alert(error.message);

        statusMessage.innerText = "Processing failed";

        console.log(error);

    })

    .finally(function() {

        applyButton.disabled = false;

        applyButton.innerText = "Apply Filter";

    });

});


// Download Result

downloadButton.addEventListener("click", function() {

    if (!resultURL) {
        return;
    }

    let link = document.createElement("a");

    link.href = resultURL;

    link.download = "processed_image.png";

    document.body.appendChild(link);

    link.click();

    document.body.removeChild(link);

});
