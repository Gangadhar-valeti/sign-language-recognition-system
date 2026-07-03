document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const btnCamera = document.getElementById("btn-camera");
    const video = document.getElementById("webcam-video");
    const canvas = document.getElementById("landmark-canvas");
    const ctx = canvas.getContext("2d");
    const placeholderText = document.getElementById("placeholder-text");
    const hudOverlay = document.getElementById("hud-overlay");
    
    // Status indicators
    const connectionStatus = document.getElementById("connection-status");
    const fpsCounter = document.getElementById("fps-counter");
    const latencyCounter = document.getElementById("latency-counter");
    const trackingStatus = document.getElementById("tracking-status");
    
    // Outputs
    const outputWord = document.getElementById("output-word");
    const outputConfidence = document.getElementById("output-confidence");
    const confidenceFill = document.getElementById("confidence-fill");
    const matrixGrid = document.getElementById("matrix-grid");
    
    // Config toggles & sliders
    const toggleMesh = document.getElementById("toggle-mesh");
    const toggleDepth = document.getElementById("toggle-depth");
    const thresholdSlider = document.getElementById("threshold-slider");
    const thresholdValue = document.getElementById("threshold-value");

    // MediaPipe Hand connections structure
    const HAND_CONNECTIONS = [
        [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
        [0, 5], [5, 6], [6, 7], [7, 8], // Index
        [0, 9], [9, 10], [10, 11], [11, 12], // Middle
        [0, 13], [13, 14], [14, 15], [15, 16], // Ring
        [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
        [5, 9], [9, 13], [13, 17], [0, 17] // Palm MCP loop
    ];

    // Engine & App states
    let modelWeights = null;
    let handLandmarker = null;
    let stream = null;
    let isCameraActive = false;
    let lastVideoTime = -1;
    let animationFrameId = null;
    let minConfidenceThreshold = 0.70;
    
    // Performance & Voice state
    let lastFrameTime = performance.now();
    let fpsSamples = [];
    let lastSpokenWord = "";

    // Highlight vocabulary items helper
    const vocabElements = {};
    document.querySelectorAll(".vocab-item").forEach(item => {
        const text = item.textContent.trim().toUpperCase().replace(/\s+/g, "_");
        vocabElements[text] = item;
    });

    // Update threshold slider events
    if (thresholdSlider && thresholdValue) {
        thresholdSlider.addEventListener("input", (e) => {
            const val = e.target.value;
            thresholdValue.textContent = `${val}%`;
            minConfidenceThreshold = val / 100;
        });
    }

    // Initialize Client-Side AI Engine (load JSON weights & MediaPipe model)
    async function initEngine() {
        try {
            connectionStatus.textContent = "Loading...";
            connectionStatus.className = "stat-value status-offline";
            
            // 1. Get model weights (fallback to global window.modelWeights if fetch fails or use directly)
            if (window.modelWeights) {
                modelWeights = window.modelWeights;
                console.log("Model weights loaded from script:", modelWeights.classes);
            } else {
                const response = await fetch("model_weights.json");
                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }
                modelWeights = await response.json();
                console.log("Model weights loaded via fetch:", modelWeights.classes);
            }
            
            // 2. Setup Fileset Resolver and HandLandmarker dynamically from ES module bundle
            const visionModule = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/vision_bundle.js");
            const { FilesetResolver, HandLandmarker } = visionModule;

            const vision = await FilesetResolver.forVisionTasks(
                "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm"
            );
            
            // 3. Load HandLandmarker
            handLandmarker = await HandLandmarker.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                    delegate: "GPU"
                },
                runningMode: "VIDEO",
                numHands: 1
            });
            
            connectionStatus.textContent = "Ready (WASM)";
            connectionStatus.className = "stat-value status-online";
            console.log("MediaPipe HandLandmarker initialized successfully.");
            
            // Enable Camera Button once model is ready
            btnCamera.disabled = false;
        } catch (error) {
            console.error("Engine loading failed:", error);
            connectionStatus.textContent = "Err Loading";
            connectionStatus.className = "stat-value status-offline";
        }
    }

    // Pre-load the engine on page load
    btnCamera.disabled = true; // Wait for engine to load
    initEngine();

    // Start/Stop Webcam
    btnCamera.addEventListener("click", async () => {
        if (!handLandmarker || !modelWeights) {
            alert("Please wait, the AI engine is still initializing.");
            return;
        }
        if (isCameraActive) {
            stopWebcam();
        } else {
            await startWebcam();
        }
    });

    // Initialize/Start Webcam
    async function startWebcam() {
        try {
            btnCamera.disabled = true;
            btnCamera.textContent = "Opening Camera...";
            
            stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: "user"
                },
                audio: false
            });
            
            video.srcObject = stream;
            
            video.onloadedmetadata = () => {
                video.play();
                isCameraActive = true;
                btnCamera.disabled = false;
                btnCamera.textContent = "🛑 Stop Webcam";
                btnCamera.classList.remove("btn-primary");
                btnCamera.classList.add("btn-danger");
                placeholderText.style.display = "none";
                hudOverlay.style.display = "block";
                
                // Begin prediction loop
                startPredictionLoop();
            };
        } catch (err) {
            console.error("Error accessing webcam: ", err);
            alert("Could not access webcam. Please verify camera permissions.");
            btnCamera.disabled = false;
            btnCamera.textContent = "📹 Start Webcam";
        }
    }

    // Stop Webcam
    function stopWebcam() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            video.srcObject = null;
        }
        
        isCameraActive = false;
        btnCamera.textContent = "📹 Start Webcam";
        btnCamera.classList.remove("btn-danger");
        btnCamera.classList.add("btn-primary");
        placeholderText.style.display = "flex";
        hudOverlay.style.display = "none";
        
        // Stop Loop
        if (animationFrameId) {
            cancelAnimationFrame(animationFrameId);
            animationFrameId = null;
        }
        
        trackingStatus.textContent = "Inactive";
        trackingStatus.className = "stat-value status-inactive";
        
        // Reset outputs
        resetOutputs();
        
        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    // Landmark normalization (Exact JS translation of Python's train.py:normalize_landmarks)
    function normalizeLandmarks(landmarks) {
        // Translate wrist (0) to origin
        const wrist = landmarks[0];
        const translated = landmarks.map(lm => ({
            x: lm.x - wrist.x,
            y: lm.y - wrist.y,
            z: lm.z - wrist.z
        }));
        
        // Scale relative to distance from wrist (0) to middle MCP (9)
        const mcp9 = translated[9];
        let scaleFactor = Math.sqrt(mcp9.x * mcp9.x + mcp9.y * mcp9.y + mcp9.z * mcp9.z);
        if (scaleFactor === 0) {
            scaleFactor = 1.0; // Avoid division by zero
        }
        
        // Flatten into 1D array of 63 components (21 landmarks x 3 coordinates)
        const flatNormalized = [];
        for (let i = 0; i < translated.length; i++) {
            flatNormalized.push(translated[i].x / scaleFactor);
            flatNormalized.push(translated[i].y / scaleFactor);
            flatNormalized.push(translated[i].z / scaleFactor);
        }
        
        return flatNormalized;
    }

    // MLP Forward Propagation
    function relu(x) {
        return Math.max(0, x);
    }

    function softmax(arr) {
        const max = Math.max(...arr);
        const exps = arr.map(x => Math.exp(x - max));
        const sum = exps.reduce((a, b) => a + b, 0);
        return exps.map(x => x / sum);
    }

    function predictSign(flatFeatures, weightsData) {
        let current = flatFeatures;
        
        // MLP Hidden & Output layers forward pass
        for (let l = 0; l < weightsData.weights.length; l++) {
            const W = weightsData.weights[l]; // weight matrix
            const b = weightsData.biases[l];   // bias vector
            const nextDim = b.length;
            const next = new Array(nextDim).fill(0);
            
            for (let j = 0; j < nextDim; j++) {
                let sum = b[j];
                for (let i = 0; i < current.length; i++) {
                    sum += current[i] * W[i][j];
                }
                // Apply ReLU for hidden layers, linear for output layer
                next[j] = (l < weightsData.weights.length - 1) ? relu(sum) : sum;
            }
            current = next;
        }
        
        // Compute softmax probabilities
        const probs = softmax(current);
        
        // Argmax to find class
        let maxIdx = 0;
        let maxVal = probs[0];
        for (let i = 1; i < probs.length; i++) {
            if (probs[i] > maxVal) {
                maxVal = probs[i];
                maxIdx = i;
            }
        }
        
        return {
            prediction: weightsData.classes[maxIdx],
            confidence: maxVal,
            probabilities: probs
        };
    }

    // Active prediction animation loop
    function startPredictionLoop() {
        function tick() {
            if (!isCameraActive) return;
            
            if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
                lastVideoTime = video.currentTime;
                
                // Align canvas resolution with video dimensions
                if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                }
                
                const startTime = performance.now();
                
                // Run local MediaPipe Hand Detection
                const results = handLandmarker.detectForVideo(video, startTime);
                
                // Clear overlay canvas
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                
                if (results.handLandmarks && results.handLandmarks.length > 0) {
                    const landmarks = results.handLandmarks[0];
                    
                    trackingStatus.textContent = "Active";
                    trackingStatus.className = "stat-value status-online";
                    
                    // 1. Predict gesture first
                    const normalized = normalizeLandmarks(landmarks);
                    const predictionResult = predictSign(normalized, modelWeights);
                    
                    const confidence = predictionResult.confidence;
                    const confidencePct = (confidence * 100).toFixed(1);
                    const hasHighConf = confidence >= minConfidenceThreshold;
                    const displayWord = hasHighConf ? predictionResult.prediction.replace(/_/g, " ") : "Sign not recognized";
                    const rawWord = predictionResult.prediction;
                    
                    // 2. Draw Hand Overlay (with bounding box and label)
                    if (toggleMesh.checked) {
                        drawHandLandmarks(landmarks, displayWord, hasHighConf ? `${confidencePct}%` : "", hasHighConf);
                    }
                    
                    // 3. Update UI telemetry
                    const inferenceTime = Math.round(performance.now() - startTime);
                    latencyCounter.textContent = `${inferenceTime} ms`;
                    calculateFPS();
                    
                    outputConfidence.textContent = `${confidencePct}%`;
                    confidenceFill.style.width = `${confidencePct}%`;
                    
                    if (!hasHighConf) {
                        confidenceFill.className = "confidence-fill low-conf";
                        outputWord.textContent = "Sign not recognized";
                        outputWord.className = "unrecognized";
                        clearVocabHighlights();
                        lastSpokenWord = "";
                    } else {
                        confidenceFill.className = "confidence-fill high-conf";
                        outputWord.textContent = displayWord;
                        outputWord.className = "recognized";
                        
                        // Highlight in vocabulary
                        highlightVocab(rawWord);
                        
                        // Trigger voice synthesis once on word change
                        if (rawWord !== lastSpokenWord) {
                            lastSpokenWord = rawWord;
                            speakWord(displayWord);
                        }
                    }
                    
                    // Draw real-time coordinates matrix console
                    renderCoordinateMatrix(landmarks);
                } else {
                    trackingStatus.textContent = "Searching...";
                    trackingStatus.className = "stat-value";
                    
                    // No Hand Detected
                    outputWord.textContent = "Sign not recognized";
                    outputWord.className = "unrecognized";
                    outputConfidence.textContent = "0.0%";
                    confidenceFill.style.width = "0%";
                    confidenceFill.className = "confidence-fill";
                    
                    clearVocabHighlights();
                    lastSpokenWord = "";
                    matrixGrid.innerHTML = `<div class="matrix-empty">No Hand Detected in Frame</div>`;
                    
                    calculateFPS();
                    latencyCounter.textContent = "0 ms";
                }
            }
            
            animationFrameId = requestAnimationFrame(tick);
        }
        
        animationFrameId = requestAnimationFrame(tick);
    }

    // Draw hand skeleton links, key points, bounding box, and tags (like handtrack.js)
    function drawHandLandmarks(landmarks, displayWord, pctStr, hasHighConf) {
        const w = canvas.width;
        const h = canvas.height;
        
        // 1. Calculate Bounding Box
        let minX = 1, minY = 1, maxX = 0, maxY = 0;
        for (const lm of landmarks) {
            if (lm.x < minX) minX = lm.x;
            if (lm.y < minY) minY = lm.y;
            if (lm.x > maxX) maxX = lm.x;
            if (lm.y > maxY) maxY = lm.y;
        }
        
        // Add padding
        const padding = 0.05;
        minX = Math.max(0, minX - padding);
        minY = Math.max(0, minY - padding);
        maxX = Math.min(1, maxX + padding);
        maxY = Math.min(1, maxY + padding);
        
        const boxX = minX * w;
        const boxY = minY * h;
        const boxW = (maxX - minX) * w;
        const boxH = (maxY - minY) * h;
        
        // 2. Draw Bounding Box Rectangle (Green if recognized, Red if not)
        ctx.strokeStyle = hasHighConf ? "rgba(16, 185, 129, 0.85)" : "rgba(239, 68, 68, 0.65)";
        ctx.lineWidth = 3;
        ctx.lineJoin = "round";
        ctx.shadowBlur = 8;
        ctx.shadowColor = hasHighConf ? "#10b981" : "#ef4444";
        ctx.strokeRect(boxX, boxY, boxW, boxH);
        ctx.shadowBlur = 0;
        
        // 3. Draw Bounding Box Label Tag
        const labelText = pctStr ? `${displayWord} (${pctStr})` : displayWord;
        ctx.font = "bold 13px 'Plus Jakarta Sans', sans-serif";
        const textWidth = ctx.measureText(labelText).width;
        const labelHeight = 22;
        const labelWidth = textWidth + 14;
        
        ctx.fillStyle = hasHighConf ? "rgba(16, 185, 129, 0.95)" : "rgba(239, 68, 68, 0.85)";
        
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") {
            ctx.roundRect(boxX - 1.5, boxY - labelHeight, labelWidth, labelHeight, [5, 5, 0, 0]);
        } else {
            ctx.rect(boxX - 1.5, boxY - labelHeight, labelWidth, labelHeight);
        }
        ctx.fill();
        
        ctx.fillStyle = "#ffffff";
        ctx.textBaseline = "middle";
        ctx.fillText(labelText, boxX + 6, boxY - labelHeight / 2);
        
        // 4. Draw connections
        ctx.strokeStyle = "rgba(99, 102, 241, 0.75)"; // Glowing indigo
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        
        for (const conn of HAND_CONNECTIONS) {
            const pt1 = landmarks[conn[0]];
            const pt2 = landmarks[conn[1]];
            
            if (pt1 && pt2) {
                ctx.beginPath();
                ctx.moveTo(pt1.x * w, pt1.y * h);
                ctx.lineTo(pt2.x * w, pt2.y * h);
                ctx.stroke();
            }
        }
        
        // 5. Draw landmarks (nodes)
        for (let i = 0; i < landmarks.length; i++) {
            const pt = landmarks[i];
            
            ctx.beginPath();
            let baseRadius = 5;
            
            if (toggleDepth.checked) {
                baseRadius = Math.max(2, Math.min(12, 6 - (pt.z * 25)));
            }
            
            ctx.arc(pt.x * w, pt.y * h, baseRadius, 0, 2 * Math.PI);
            
            const isFingertip = [4, 8, 12, 16, 20].includes(i);
            if (isFingertip) {
                ctx.fillStyle = "#ec4899"; // Neon pink tips
                ctx.shadowColor = "#ec4899";
                ctx.shadowBlur = 8;
            } else if (i === 0) {
                ctx.fillStyle = "#3b82f6"; // Electric blue wrist
                ctx.shadowColor = "#3b82f6";
                ctx.shadowBlur = 10;
            } else {
                ctx.fillStyle = "#a855f7"; // Violet joints
                ctx.shadowBlur = 0;
            }
            ctx.fill();
        }
        ctx.shadowBlur = 0;
    }

    // Render coordinate matrix values in HUD console panel
    function renderCoordinateMatrix(landmarks) {
        matrixGrid.innerHTML = "";
        
        // Indices: Wrist (0), Index Tip (8), Middle Tip (12), Ring Tip (16), Pinky Tip (20)
        const displayIndices = [0, 8, 12, 16, 20];
        const labelsMap = {
            0: "WRIST (0)",
            8: "IDX_TIP (8)",
            12: "MID_TIP (12)",
            16: "RNG_TIP (16)",
            20: "PNK_TIP (20)"
        };
        
        displayIndices.forEach(idx => {
            const lm = landmarks[idx];
            if (!lm) return;
            
            const cellLabel = document.createElement("div");
            cellLabel.className = "matrix-item highlight";
            cellLabel.textContent = labelsMap[idx];
            
            const cellX = document.createElement("div");
            cellX.className = "matrix-item";
            cellX.textContent = `X: ${lm.x.toFixed(4)}`;
            
            const cellY = document.createElement("div");
            cellY.className = "matrix-item";
            cellY.textContent = `Y: ${lm.y.toFixed(4)}`;
            
            matrixGrid.appendChild(cellLabel);
            matrixGrid.appendChild(cellX);
            matrixGrid.appendChild(cellY);
        });
    }

    // Vocabulary panel highlights
    function highlightVocab(word) {
        clearVocabHighlights();
        
        // Format word: "THANK_YOU" -> "THANK YOU" matches HTML layout
        let lookupKey = word.toUpperCase();
        if (lookupKey === "THANK_YOU") {
            lookupKey = "THANK_YOU";
        }
        
        const el = vocabElements[lookupKey] || vocabElements[lookupKey.replace(/_/g, " ")];
        if (el) {
            el.classList.add("active");
            el.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
    }

    function clearVocabHighlights() {
        document.querySelectorAll(".vocab-item").forEach(item => {
            item.classList.remove("active");
        });
    }

    // Reset output elements
    function resetOutputs() {
        outputWord.textContent = "Sign not recognized";
        outputWord.className = "unrecognized";
        outputConfidence.textContent = "0.0%";
        confidenceFill.style.width = "0%";
        confidenceFill.className = "confidence-fill";
        fpsCounter.textContent = "0";
        latencyCounter.textContent = "0 ms";
        clearVocabHighlights();
        lastSpokenWord = "";
        matrixGrid.innerHTML = `<div class="matrix-empty">Awaiting Hand Landmark Stream...</div>`;
    }

    // Measure FPS
    function calculateFPS() {
        const now = performance.now();
        const delta = now - lastFrameTime;
        lastFrameTime = now;
        
        const fps = Math.round(1000 / delta);
        fpsSamples.push(fps);
        
        if (fpsSamples.length > 30) {
            fpsSamples.shift();
        }
        
        const avgFps = Math.round(fpsSamples.reduce((a, b) => a + b, 0) / fpsSamples.length);
        fpsCounter.textContent = avgFps;
    }

    // Voice narration
    function speakWord(word) {
        if ('speechSynthesis' in window) {
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(word);
            utterance.rate = 1.0; 
            utterance.pitch = 1.05;
            window.speechSynthesis.speak(utterance);
        }
    }
});
