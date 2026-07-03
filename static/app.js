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
    
    // Config toggles
    const toggleMesh = document.getElementById("toggle-mesh");
    const toggleDepth = document.getElementById("toggle-depth");

    // MediaPipe Hand connections structure
    const HAND_CONNECTIONS = [
        [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
        [0, 5], [5, 6], [6, 7], [7, 8], // Index
        [0, 9], [9, 10], [10, 11], [11, 12], // Middle
        [0, 13], [13, 14], [14, 15], [15, 16], // Ring
        [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
        [5, 9], [9, 13], [13, 17], [0, 17] // Palm MCP loop
    ];

    // App state variables
    let stream = null;
    let ws = null;
    let isCameraActive = false;
    let isProcessing = false;
    let frameIntervalId = null;

    // --- DEPLOYMENT CONFIGURATION ---
    // If deploying the static frontend on Vercel and backend on Render,
    // set your Render app host below (e.g., "my-sign-app.onrender.com").
    const RENDER_BACKEND_HOST = "sign-language-recognition-system.onrender.com"; 

    const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    let wsUrl = `${wsProtocol}//${window.location.host}/ws/predict`;
    let predictUrl = "/predict";

    // Automatically route to Render if running on Vercel
    if (window.location.host.includes("vercel.app") && RENDER_BACKEND_HOST) {
        wsUrl = `wss://${RENDER_BACKEND_HOST}/ws/predict`;
        predictUrl = `https://${RENDER_BACKEND_HOST}/predict`;
    }

    let useWebSocket = true;
    let lastSpokenWord = "";
    
    // Performance metrics
    let lastFrameTime = performance.now();
    let fpsSamples = [];
    let frameSendTime = 0;
    
    // Create an offline canvas for grabbing frame data URLs
    const offlineCanvas = document.createElement("canvas");
    const offlineCtx = offlineCanvas.getContext("2d");

    // Start/Stop Webcam
    btnCamera.addEventListener("click", async () => {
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
            btnCamera.textContent = "Connecting...";
            
            stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: "user"
                },
                audio: false
            });
            
            video.srcObject = stream;
            
            // Wait for video metadata to load to get dimensions
            video.onloadedmetadata = () => {
                video.play();
                isCameraActive = true;
                btnCamera.disabled = false;
                btnCamera.textContent = "🛑 Stop Webcam";
                btnCamera.classList.remove("btn-primary");
                btnCamera.classList.add("btn-danger");
                placeholderText.style.display = "none";
                hudOverlay.style.display = "block";
                
                // Initialize WebSocket connection
                connectWebSocket();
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
        
        // Reset states
        isProcessing = false;
        trackingStatus.textContent = "Inactive";
        trackingStatus.className = "stat-value status-inactive";
        
        // Reset outputs
        resetOutputs();
        
        // Disconnect WebSocket
        if (ws) {
            ws.close();
        }
        
        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    // Connect WebSocket
    function connectWebSocket() {
        connectionStatus.textContent = "Connecting...";
        connectionStatus.className = "stat-value";
        useWebSocket = true;
        
        try {
            ws = new WebSocket(wsUrl);
            
            ws.onopen = () => {
                console.log("WebSocket connected.");
                useWebSocket = true;
                connectionStatus.textContent = "Online";
                connectionStatus.className = "stat-value status-online";
                
                // Begin frame capture loop once socket is open
                startFrameLoop();
            };
            
            ws.onclose = () => {
                console.log("WebSocket disconnected.");
                if (useWebSocket && isCameraActive) {
                    console.log("WebSocket connection closed. Falling back to HTTP POST.");
                    useWebSocket = false;
                    connectionStatus.textContent = "HTTP Fallback";
                    connectionStatus.className = "stat-value status-online";
                    startFrameLoop();
                } else if (!isCameraActive) {
                    connectionStatus.textContent = "Offline";
                    connectionStatus.className = "stat-value status-offline";
                    trackingStatus.textContent = "Inactive";
                    trackingStatus.className = "stat-value status-inactive";
                    stopFrameLoop();
                }
            };
            
            ws.onerror = (error) => {
                console.error("WebSocket error: ", error);
                if (useWebSocket && isCameraActive) {
                    console.log("WebSocket failed. Falling back to HTTP POST.");
                    useWebSocket = false;
                    connectionStatus.textContent = "HTTP Fallback";
                    connectionStatus.className = "stat-value status-online";
                    startFrameLoop();
                }
            };
            
            ws.onmessage = (event) => {
                const rtt = Math.round(performance.now() - frameSendTime);
                latencyCounter.textContent = `${rtt} ms`;
                calculateFPS();
                const result = JSON.parse(event.data);
                handlePredictionResult(result);
                isProcessing = false;
            };
        } catch (e) {
            console.error("WebSocket construction failed. Falling back to HTTP POST: ", e);
            useWebSocket = false;
            connectionStatus.textContent = "HTTP Fallback";
            connectionStatus.className = "stat-value status-online";
            startFrameLoop();
        }
    }

    // Capture Frame Loop
    function startFrameLoop() {
        isProcessing = false;
        
        function loop() {
            if (!isCameraActive) {
                return;
            }
            if (useWebSocket && (!ws || ws.readyState !== WebSocket.OPEN)) {
                return;
            }
            
            if (!isProcessing) {
                sendFrame();
            }
            
            if (useWebSocket) {
                frameIntervalId = requestAnimationFrame(loop);
            } else {
                // Rate limit HTTP requests to ~10 FPS (100ms) to avoid serverless rate limiting/blocking
                frameIntervalId = setTimeout(() => {
                    requestAnimationFrame(loop);
                }, 100);
            }
        }
        
        if (useWebSocket) {
            frameIntervalId = requestAnimationFrame(loop);
        } else {
            frameIntervalId = setTimeout(() => {
                requestAnimationFrame(loop);
            }, 100);
        }
    }

    function stopFrameLoop() {
        if (frameIntervalId) {
            if (useWebSocket) {
                cancelAnimationFrame(frameIntervalId);
            } else {
                clearTimeout(frameIntervalId);
            }
            frameIntervalId = null;
        }
    }

    // Capture and send frame
    function sendFrame() {
        if (video.videoWidth === 0 || video.videoHeight === 0) return;
        
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            offlineCanvas.width = video.videoWidth;
            offlineCanvas.height = video.videoHeight;
        }
        
        isProcessing = true;
        frameSendTime = performance.now();
        offlineCtx.drawImage(video, 0, 0, offlineCanvas.width, offlineCanvas.height);
        const dataUrl = offlineCanvas.toDataURL("image/jpeg", 0.6);
        
        if (useWebSocket && ws && ws.readyState === WebSocket.OPEN) {
            ws.send(dataUrl);
        } else {
            // HTTP POST Fallback
            fetch(predictUrl, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ image_base64: dataUrl })
            })
            .then(res => {
                if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
                return res.json();
            })
            .then(result => {
                const rtt = Math.round(performance.now() - frameSendTime);
                latencyCounter.textContent = `${rtt} ms`;
                calculateFPS();
                handlePredictionResult(result);
                isProcessing = false;
            })
            .catch(err => {
                console.error("HTTP Predict error:", err);
                isProcessing = false;
            });
        }
    }

    // Handle results returned from Python Backend
    function handlePredictionResult(result) {
        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        if (result.detected) {
            trackingStatus.textContent = "Active";
            trackingStatus.className = "stat-value status-active";
            
            // Draw skeleton landmarks
            if (toggleMesh.checked) {
                drawHandLandmarks(result.landmarks);
            }
            
            // Render prediction output (CONFIDENCE >= 70% requirement)
            const confidence = result.confidence;
            const confidencePct = (confidence * 100).toFixed(1);
            
            outputConfidence.textContent = `${confidencePct}%`;
            confidenceFill.style.width = `${confidencePct}%`;
            
            // Apply gradient color classes based on confidence levels
            if (confidence < 0.70) {
                confidenceFill.className = "confidence-fill low-conf";
                outputWord.textContent = "Sign not recognized";
                outputWord.className = "unrecognized";
                lastSpokenWord = "";
            } else {
                confidenceFill.className = "confidence-fill high-conf";
                outputWord.textContent = result.prediction;
                outputWord.className = "recognized";
                
                // Speak the recognized sign if it changes
                if (result.prediction !== lastSpokenWord) {
                    lastSpokenWord = result.prediction;
                    speakWord(result.prediction);
                }
            }
            
            // Render coordinate stream matrix
            renderCoordinateMatrix(result.landmarks);
            
        } else {
            trackingStatus.textContent = "Searching...";
            trackingStatus.className = "stat-value";
            
            // No hand detected
            outputWord.textContent = "Sign not recognized";
            outputWord.className = "unrecognized";
            outputConfidence.textContent = "0.0%";
            confidenceFill.style.width = "0%";
            confidenceFill.className = "confidence-fill";
            
            lastSpokenWord = ""; // Reset speaker
            matrixGrid.innerHTML = `<div class="matrix-empty">No Hand Detected in Frame</div>`;
        }
    }

    // Draw hand skeleton links and key points
    function drawHandLandmarks(landmarks) {
        const w = canvas.width;
        const h = canvas.height;
        
        // 1. Draw connections
        ctx.strokeStyle = "rgba(99, 102, 241, 0.7)"; // Neon indigo line
        ctx.lineWidth = 3;
        ctx.shadowBlur = 0;
        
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
        
        // 2. Draw landmark points
        for (let i = 0; i < landmarks.length; i++) {
            const pt = landmarks[i];
            
            ctx.beginPath();
            ctx.arc(pt.x * w, pt.y * h, 5, 0, 2 * Math.PI);
            
            // Glow depth styling
            if (toggleDepth.checked) {
                // Closer z = negative = glowing violet, Further z = positive = fading blue
                // Map z depth to radius and color
                const depthScale = Math.max(2, Math.min(10, 6 - (pt.z * 15)));
                ctx.arc(pt.x * w, pt.y * h, depthScale, 0, 2 * Math.PI);
            }
            
            // Different colors for fingertips
            const isFingertip = [4, 8, 12, 16, 20].includes(i);
            if (isFingertip) {
                ctx.fillStyle = "#ec4899"; // Neon pink tips
                ctx.shadowColor = "#ec4899";
                ctx.shadowBlur = 10;
            } else if (i === 0) {
                ctx.fillStyle = "#3b82f6"; // Blue wrist
                ctx.shadowColor = "#3b82f6";
                ctx.shadowBlur = 8;
            } else {
                ctx.fillStyle = "#a855f7"; // Violet joints
                ctx.shadowBlur = 0;
            }
            
            ctx.fill();
        }
        
        // Reset shadow properties for other drawing calls
        ctx.shadowBlur = 0;
    }

    // Render coordinates in the HUD console grid
    function renderCoordinateMatrix(landmarks) {
        matrixGrid.innerHTML = "";
        
        // Select specific keypoints to display to avoid crowding the UI
        // Wrist (0), Index Tip (8), Middle Tip (12)
        const keyIndices = [0, 8, 12];
        const keyLabels = { 0: "WRIST (0)", 8: "IDX_TIP (8)", 12: "MID_TIP (12)" };
        
        keyIndices.forEach(idx => {
            const lm = landmarks[idx];
            if (!lm) return;
            
            const cellLabel = document.createElement("div");
            cellLabel.className = "matrix-item highlight";
            cellLabel.textContent = keyLabels[idx];
            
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
        
        // Add another row for Ring and Pinky tip coordinates
        const extraIndices = [16, 20];
        const extraLabels = { 16: "RNG_TIP(16)", 20: "PNK_TIP(20)" };
        
        extraIndices.forEach(idx => {
            const lm = landmarks[idx];
            if (!lm) return;
            
            const cellLabel = document.createElement("div");
            cellLabel.className = "matrix-item highlight";
            cellLabel.textContent = extraLabels[idx];
            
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

    // Reset output display variables
    function resetOutputs() {
        outputWord.textContent = "Sign not recognized";
        outputWord.className = "unrecognized";
        outputConfidence.textContent = "0.0%";
        confidenceFill.style.width = "0%";
        confidenceFill.className = "confidence-fill";
        fpsCounter.textContent = "0";
        latencyCounter.textContent = "0 ms";
        lastSpokenWord = ""; // Reset speaker
        matrixGrid.innerHTML = `<div class="matrix-empty">Awaiting Hand Landmark Stream...</div>`;
    }

    // Measure system FPS
    function calculateFPS() {
        const now = performance.now();
        const delta = now - lastFrameTime;
        lastFrameTime = now;
        
        const fps = Math.round(1000 / delta);
        fpsSamples.push(fps);
        
        if (fpsSamples.length > 30) {
            fpsSamples.shift();
        }
        
        // Take average FPS over the window size
        const avgFps = Math.round(fpsSamples.reduce((a, b) => a + b, 0) / fpsSamples.length);
        fpsCounter.textContent = avgFps;
    }

    // Text-to-Speech Voice Narration helper
    function speakWord(word) {
        if ('speechSynthesis' in window) {
            // Cancel any current speech to talk immediately
            window.speechSynthesis.cancel();
            
            // Clean formatting (e.g. replace underscore with space)
            const cleanedText = word.replace(/_/g, " ").toLowerCase();
            const utterance = new SpeechSynthesisUtterance(cleanedText);
            
            // Clear voice speed customization
            utterance.rate = 0.95; 
            utterance.pitch = 1.0;
            
            window.speechSynthesis.speak(utterance);
        }
    }
});
