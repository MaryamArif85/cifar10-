const imageInput = document.getElementById('imageInput');
const imagePreview = document.getElementById('imagePreview');
const predictBtn = document.getElementById('predictBtn');
const resultBox = document.getElementById('result');
const predictionText = document.getElementById('predictionText');
const confidenceText = document.getElementById('confidenceText');
const loader = document.getElementById('loader');

let selectedFile = null;

// Show image preview
imageInput.addEventListener('change', (e) => {
    selectedFile = e.target.files[0];
    if (selectedFile) {
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.style.display = 'block';
        }
        reader.readAsDataURL(selectedFile);
        resultBox.style.display = 'none';
    }
});

// Send to API
predictBtn.addEventListener('click', async () => {
    if (!selectedFile) {
        alert('Please select an image first!');
        return;
    }

    const formData = new FormData();
    formData.append('file', selectedFile);

    loader.style.display = 'block';
    resultBox.style.display = 'none';

    try {
        const response = await fetch('/predict/image', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        loader.style.display = 'none';

        if (response.ok) {
            predictionText.innerText = data.prediction;
            confidenceText.innerText = (data.confidence * 100).toFixed(2);
            resultBox.style.display = 'block';
        } else {
            alert('Error: ' + data.detail);
        }
    } catch (error) {
        loader.style.display = 'none';
        alert('Failed to connect to server: ' + error);
    }
});