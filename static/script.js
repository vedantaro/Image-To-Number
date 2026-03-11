// ── Toast (show error/info message for 3 seconds) ──
function showToast(msg) {
    const toast = document.getElementById("toast");
    toast.textContent = msg;
    toast.classList.add("show");
    setTimeout(() => toast.classList.remove("show"), 3000);
}


// ── Sample images list (filename + label) ──
const sampleImages = [
    { file: "0.jpg", label: "0" },
    { file: "1.png", label: "1" },
    { file: "2.jpg", label: "2" },
    { file: "3.png", label: "3" },
    { file: "4.png", label: "4" },
    { file: "5.jpg", label: "5" },
    { file: "6.jpg", label: "6" },
    { file: "7.png", label: "7" },
    { file: "8.jpg", label: "8" },
    { file: "9.png", label: "9" },
];


// ── Send image to backend and get prediction ──
function Prediction(file) {
    const formData = new FormData();
    formData.append("image", file); // attach image file

    return fetch(`/predict`, { method: "POST", body: formData })
        .then(res => res.json())
        .then(data => {
            if (data.error) return showToast(data.error);
            updateGraph(data.confidence, data.prediction); // update bars with result
        })
        .catch(() => showToast("Connection failed. Is the server running?"));
}


// ── Update graph bars with prediction confidence ──
function updateGraph(confidence, prediction) {
    const bars = document.querySelectorAll(".Number_Graph .bar");
    const digits = document.querySelectorAll(".Number_Graph .bar-digit");

    bars.forEach((bar, i) => {
        bar.style.height = Math.max(4, confidence[i] * 100) + "%"; // min 4% so bar is visible
        bar.classList.toggle("active", i === prediction); // highlight predicted digit
    });

    digits.forEach((digit, i) => {
        digit.classList.toggle("active", i === prediction); // highlight predicted digit label
    });
}

// ── Reset graph to random heights (no prediction) ──
function resetGraph() {
    const bars = document.querySelectorAll(".Number_Graph .bar");
    const digits = document.querySelectorAll(".Number_Graph .bar-digit");

    bars.forEach(bar => {
        bar.style.height = (20 + Math.random() * 60) + "%";
        bar.classList.remove("active");
    });

    digits.forEach(digit => digit.classList.remove("active"));
}


// ── Handle file (show preview + send to API) ──
function handleFile(file) {
    if (!file) return;
    document.getElementById("previewImg").src = URL.createObjectURL(file); // show image preview
    document.getElementById("cardState").classList.add("hidden"); // hide upload icon
    document.getElementById("previewState").classList.add("active"); // show preview
    Prediction(file); // send to API
}


// ── Build number graph (create 0-9 bars and labels) ──
function buildNumberGraph() {
    const barsRow = document.querySelector(".Number_Graph .Bars");
    const digitsRow = document.querySelector(".Number_Graph .digit");

    for (let i = 0; i <= 9; i++) {
        const bar = document.createElement("div");
        bar.className = "bar";
        bar.dataset.digit = i;
        bar.style.height = (20 + Math.random() * 60) + "%"; // random height initially
        barsRow.appendChild(bar);

        const digit = document.createElement("span");
        digit.className = "bar-digit";
        digit.textContent = i;
        digitsRow.appendChild(digit);
    }
}


// ── Load sample images into scroll track ──
function loadSampleImages() {
    const Track = document.getElementById("scrollTrack");

    [...sampleImages, ...sampleImages, ...sampleImages].forEach((img) => { // duplicate for infinite scroll
        const Thumb = document.createElement("div")
        Thumb.className = "thumb"

        const Img_Element = document.createElement("img")
        Img_Element.src = `/samples/${img.file}`
        Img_Element.alt = `Digit ${img.label}`;

        Thumb.addEventListener("click", async () => {
            switchMode(uploadModeBtn); // switch to upload tab
            const res = await fetch(Img_Element.src); // fetch sample image
            const blob = await res.blob();
            handleFile(new File([blob], img.file)); // send as file to API
        })

        Thumb.appendChild(Img_Element);
        Track.appendChild(Thumb);
    })
}


// ── Handle image URL input (fetch on Enter key) ──
function Image_URL() {
    const URL_Input = document.getElementById("urlInput");
    URL_Input.addEventListener("keydown", async (e) => {
        if (e.key !== "Enter") return; // only trigger on Enter
        const url = URL_Input.value.trim();
        if (!url) return;

        const res = await fetch(`/fetch-image?url=${encodeURIComponent(url)}`); // proxy through backend
        const blob = await res.blob();
        handleFile(new File([blob], "url-image.png"));
    })
}


// ── Mode toggle (switch between Upload and Draw) ──
function switchMode(btn) {
    const isUpload = btn === uploadModeBtn;
    uploadMode.classList.toggle("hidden", !isUpload);
    drawMode.classList.toggle("hidden", isUpload);
    uploadModeBtn.classList.toggle("active", isUpload);
    drawModeBtn.classList.toggle("active", !isUpload);
    modePill.classList.toggle("right", !isUpload); // slide pill indicator

    // Reset upload preview when switching to upload
    if (isUpload) {
        document.getElementById("cardState").classList.remove("hidden");
        document.getElementById("previewState").classList.remove("active");
    }

    resetGraph();
}


// ── File upload events (click, drag & drop) ──
dropArea.addEventListener("click", () => fileInput.click()); // click to open file picker
fileInput.addEventListener("change", (e) => handleFile(e.target.files[0])); // file selected
dropArea.addEventListener("dragover", (e) => e.preventDefault()); // allow drop
dropArea.addEventListener("drop", (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); }); // dropped file

// ── Mode toggle events ──
uploadModeBtn.addEventListener("click", () => switchMode(uploadModeBtn));
drawModeBtn.addEventListener("click", () => switchMode(drawModeBtn));

// ── Initialize ──
Image_URL()
buildNumberGraph()
loadSampleImages()


// ── Canvas Setup ──
const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
let drawing = false;

// Pen settings
ctx.strokeStyle = "white";
ctx.lineWidth = 12;
ctx.lineCap = "round";

// Get scaled position (maps screen coords to canvas coords)
function getPos(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const touch = e.touches ? e.touches[0] : e;
    return {
        x: (touch.clientX - rect.left) * scaleX,
        y: (touch.clientY - rect.top) * scaleY
    };
}

// Start drawing
function startDraw(e) {
    e.preventDefault();
    drawing = true;
    canvasHint.classList.add("hidden");
    const pos = getPos(e);
    ctx.beginPath();
    ctx.moveTo(pos.x, pos.y);
}

// Draw line
function moveDraw(e) {
    e.preventDefault();
    if (!drawing) return;
    const pos = getPos(e);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
}

// Stop drawing
function stopDraw() { drawing = false; }

// Mouse events
canvas.addEventListener("mousedown", startDraw);
canvas.addEventListener("mousemove", moveDraw);
canvas.addEventListener("mouseup", stopDraw);
canvas.addEventListener("mouseleave", stopDraw);

// Touch events (mobile)
canvas.addEventListener("touchstart", startDraw);
canvas.addEventListener("touchmove", moveDraw);
canvas.addEventListener("touchend", stopDraw);

// Clear canvas
clearCanvasBtn.addEventListener("click", () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    canvasHint.classList.remove("hidden");
    resetGraph(); // reset bars to default
});

// Predict from canvas
predictCanvasBtn.addEventListener("click", () => {
    canvas.toBlob((blob) => {
        handleFile(new File([blob], "drawing.png"));
    });
});
