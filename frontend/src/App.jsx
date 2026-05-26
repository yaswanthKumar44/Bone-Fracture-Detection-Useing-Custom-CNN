import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as ort from 'onnxruntime-web';
import localforage from 'localforage';
import {
  Upload, Thermometer, ShieldCheck, Image as ImageIcon, Loader2,
  AlertCircle, Smartphone, ZapOff, Trash2, Filter, Clock,
  Activity, Brain, Zap, CheckCircle2, XCircle, Flame
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

// Initialize localforage
localforage.config({
  name: 'BoneAISol',
  storeName: 'prediction_history'
});

const BODY_PARTS = [
  "XR_ELBOW", "XR_FINGER", "XR_FOREARM",
  "XR_HAND", "XR_HUMERUS", "XR_SHOULDER", "XR_WRIST"
];

const FILTER_OPTIONS = [
  { label: 'All', value: 'all' },
  { label: '24 Hours', value: '24h' },
  { label: '7 Days', value: '7d' },
  { label: '30 Days', value: '30d' },
];

function filterHistory(history, filter) {
  if (filter === 'all') return history;
  const now = Date.now();
  const ranges = { '24h': 86400000, '7d': 604800000, '30d': 2592000000 };
  const cutoff = now - ranges[filter];
  return history.filter(item => item.timestamp && item.timestamp >= cutoff);
}

// --- Occlusion Sensitivity Heatmap (true model-based Grad-CAM alternative) ---
// Instead of fake edge detection, this occludes each region of the image,
// re-runs the model, and measures how the prediction changes.
// Regions that cause the biggest prediction drop when occluded are the most important.

const GRAD_GRID = 6; // 6x6 grid = 36 model forward passes (better performance/accuracy balance)

function bilinearUpsample(smallMap, gridSize, targetW, targetH) {
  const result = new Float32Array(targetW * targetH);
  for (let y = 0; y < targetH; y++) {
    for (let x = 0; x < targetW; x++) {
      const gx = (x / targetW) * (gridSize - 1);
      const gy = (y / targetH) * (gridSize - 1);
      const x0 = Math.floor(gx), y0 = Math.floor(gy);
      const x1 = Math.min(x0 + 1, gridSize - 1);
      const y1 = Math.min(y0 + 1, gridSize - 1);
      const xf = gx - x0, yf = gy - y0;
      result[y * targetW + x] =
        smallMap[y0 * gridSize + x0] * (1 - xf) * (1 - yf) +
        smallMap[y0 * gridSize + x1] * xf * (1 - yf) +
        smallMap[y1 * gridSize + x0] * (1 - xf) * yf +
        smallMap[y1 * gridSize + x1] * xf * yf;
    }
  }
  return result;
}

function gaussianBlur2D(data, w, h, sigma) {
  const ks = Math.ceil(sigma * 3) * 2 + 1;
  const half = Math.floor(ks / 2);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let sum = 0, wt = 0;
      for (let ky = -half; ky <= half; ky++) {
        for (let kx = -half; kx <= half; kx++) {
          const ny = y + ky, nx = x + kx;
          if (ny >= 0 && ny < h && nx >= 0 && nx < w) {
            const g = Math.exp(-(kx * kx + ky * ky) / (2 * sigma * sigma));
            sum += data[ny * w + nx] * g;
            wt += g;
          }
        }
      }
      out[y * w + x] = sum / wt;
    }
  }
  return out;
}

function renderHeatmapOverlay(imageSrc, sensitivityMap, gridSize) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const W = img.width, H = img.height;
      // Upsample 7x7 sensitivity map to full image size
      let upsampled = bilinearUpsample(sensitivityMap, gridSize, W, H);
      // Smooth with Gaussian blur
      upsampled = gaussianBlur2D(upsampled, W, H, 14);
      // Normalize to 0..1
      let maxVal = 0;
      for (let i = 0; i < upsampled.length; i++) maxVal = Math.max(maxVal, upsampled[i]);
      if (maxVal > 0) for (let i = 0; i < upsampled.length; i++) upsampled[i] /= maxVal;
      // Jet colormap overlay
      const overlay = new Uint8ClampedArray(W * H * 4);
      for (let i = 0; i < W * H; i++) {
        const t = upsampled[i];
        let r, g, b;
        if (t < 0.25) { r = 0; g = t / 0.25 * 255; b = 255; }
        else if (t < 0.5) { r = 0; g = 255; b = (1 - (t - 0.25) / 0.25) * 255; }
        else if (t < 0.75) { r = (t - 0.5) / 0.25 * 255; g = 255; b = 0; }
        else { r = 255; g = (1 - (t - 0.75) / 0.25) * 255; b = 0; }
        overlay[i * 4] = r;
        overlay[i * 4 + 1] = g;
        overlay[i * 4 + 2] = b;
        overlay[i * 4 + 3] = Math.floor(t * 190);
      }
      // Composite original + heatmap
      const outCanvas = document.createElement('canvas');
      outCanvas.width = W; outCanvas.height = H;
      const outCtx = outCanvas.getContext('2d');
      outCtx.drawImage(img, 0, 0, W, H);
      const overlayImg = new ImageData(new Uint8ClampedArray(overlay), W, H);
      const tmp = document.createElement('canvas');
      tmp.width = W; tmp.height = H;
      const tmpCtx = tmp.getContext('2d');
      tmpCtx.putImageData(overlayImg, 0, 0);
      outCtx.globalAlpha = 0.6;
      outCtx.drawImage(tmp, 0, 0);
      outCtx.globalAlpha = 1.0;
      resolve(outCanvas.toDataURL('image/png'));
    };
    img.src = imageSrc;
  });
}

// --------- App Component ----------
function App() {
  const [view, setView] = useState('dashboard');
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [historyFilter, setHistoryFilter] = useState('all');
  const [gradCamUrl, setGradCamUrl] = useState(null);
  const [showGradCam, setShowGradCam] = useState(false);
  const [activeTab, setActiveTab] = useState('original'); // 'original' | 'gradcam'
  const [gradCamProgress, setGradCamProgress] = useState(0);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  const sessionRef = useRef(null);
  const gradCamAbortRef = useRef(0); // Cancellation counter
  const originalImageDataRef = useRef(null);
  const originalDimsRef = useRef({ w: 0, h: 0 });

  useEffect(() => {
    loadModel();
    fetchHistory();
  }, []);

  const loadModel = async () => {
    try {
      sessionRef.current = await ort.InferenceSession.create('models/model.onnx', {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all'
      });
      setModelLoaded(true);
    } catch (err) {
      setError('Failed to load AI model. Please restart the app.');
    }
  };

  const fetchHistory = async () => {
    try {
      const data = await localforage.getItem('history') || [];
      setHistory(data.sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0)));
    } catch (err) { /* ignore */ }
  };

  const onFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
      setGradCamUrl(null);
      setShowGradCam(false);
      setActiveTab('original');
    }
  };

  const preprocess = async (imageSrc) => {
    const img = new Image();
    img.src = imageSrc;
    await img.decode();

    const canvas = document.createElement('canvas');
    canvas.width = 224;
    canvas.height = 224;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, 224, 224);

    const imageData = ctx.getImageData(0, 0, 224, 224).data;
    // Store original image data for Grad-CAM
    originalImageDataRef.current = imageData;
    originalDimsRef.current = { w: 224, h: 224 };

    const float32Data = new Float32Array(3 * 224 * 224);
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    for (let j = 0; j < 224 * 224; j++) {
      float32Data[j] = (imageData[j * 4] / 255.0 - mean[0]) / std[0];
      float32Data[j + 224 * 224] = (imageData[j * 4 + 1] / 255.0 - mean[1]) / std[1];
      float32Data[j + 2 * 224 * 224] = (imageData[j * 4 + 2] / 255.0 - mean[2]) / std[2];
    }
    return new ort.Tensor('float32', float32Data, [1, 3, 224, 224]);
  };

  // Occlusion Sensitivity: occlude each grid cell, re-run model,
  // measure prediction change to build a true model-attention heatmap.
  // Uses setTimeout yields to keep the UI responsive during computation.
  const computeGradCam = async (imageSrc, isFractured, rawProb) => {
    if (!sessionRef.current) return;

    // Increment abort ID to cancel any previous runs
    const abortId = ++gradCamAbortRef.current;

    setGradCamProgress(0);

    try {
      const SIZE = 224;
      const PATCH = Math.ceil(SIZE / GRAD_GRID);

      // Load & preprocess image
      const img = new Image();
      img.src = imageSrc;
      await img.decode();
      const canvas = document.createElement('canvas');
      canvas.width = SIZE; canvas.height = SIZE;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, SIZE, SIZE);
      const pixels = ctx.getImageData(0, 0, SIZE, SIZE).data;

      const mean = [0.485, 0.456, 0.406];
      const std = [0.229, 0.224, 0.225];
      const origFloat = new Float32Array(3 * SIZE * SIZE);
      for (let j = 0; j < SIZE * SIZE; j++) {
        origFloat[j] = (pixels[j * 4] / 255.0 - mean[0]) / std[0];
        origFloat[j + SIZE * SIZE] = (pixels[j * 4 + 1] / 255.0 - mean[1]) / std[1];
        origFloat[j + 2 * SIZE * SIZE] = (pixels[j * 4 + 2] / 255.0 - mean[2]) / std[2];
      }

      const sensitivityMap = new Float32Array(GRAD_GRID * GRAD_GRID);
      const total = GRAD_GRID * GRAD_GRID;
      let done = 0;

      for (let gy = 0; gy < GRAD_GRID; gy++) {
        for (let gx = 0; gx < GRAD_GRID; gx++) {
          // Check for cancellation
          if (abortId !== gradCamAbortRef.current) return;

          const occluded = new Float32Array(origFloat);
          const sx = gx * PATCH, sy = gy * PATCH;
          const ex = Math.min(sx + PATCH, SIZE), ey = Math.min(sy + PATCH, SIZE);

          for (let c = 0; c < 3; c++) {
            for (let y = sy; y < ey; y++) {
              for (let x = sx; x < ex; x++) {
                occluded[c * SIZE * SIZE + y * SIZE + x] = 0;
              }
            }
          }

          const tensor = new ort.Tensor('float32', occluded, [1, 3, SIZE, SIZE]);
          const output = await sessionRef.current.run({ input: tensor });
          const logit = output.fracture_logits.data[0];
          const occProb = 1 / (1 + Math.exp(-logit));

          // Sensitivity is the drop in probability for the predicted class
          if (isFractured) {
            sensitivityMap[gy * GRAD_GRID + gx] = Math.max(0, rawProb - occProb);
          } else {
            sensitivityMap[gy * GRAD_GRID + gx] = Math.max(0, (1 - rawProb) - (1 - occProb));
          }

          done++;
          setGradCamProgress(Math.round((done / total) * 100));

          // Yield to the event loop with a slightly longer delay to ensure OS/Browser can catch up
          await new Promise(r => setTimeout(r, 20));
        }
      }

      // Check for cancellation one last time before heavy rendering
      if (abortId !== gradCamAbortRef.current) return;

      // Render the heatmap overlay on the original full-size image
      const url = await renderHeatmapOverlay(imageSrc, sensitivityMap, GRAD_GRID);
      setGradCamUrl(url);
      setShowGradCam(true);
      setActiveTab('gradcam');
      setGradCamProgress(100);
    } catch (err) {
      console.error('Grad-CAM computation failed:', err);
      setGradCamProgress(0);
    } finally {
      if (abortId === gradCamAbortRef.current) {
        setIsAnalyzing(false);
      }
    }
  };

  const onRunInference = async () => {
    if (!selectedFile || !sessionRef.current || isAnalyzing) return;

    setLoading(true);
    setIsAnalyzing(true);
    setError(null);
    setResult(null);
    setGradCamUrl(null);
    setGradCamProgress(0);
    setActiveTab('original');

    try {
      const inputTensor = await preprocess(preview);
      const feeds = { input: inputTensor };
      const output = await sessionRef.current.run(feeds);

      const fracLogits = output.fracture_logits.data[0];
      const bodyLogits = Array.from(output.body_logits.data);
      const prob = 1 / (1 + Math.exp(-fracLogits));

      // Threshold calibrated based on model script logic: prob > 0.5 is Fractured
      const is_fractured = prob > 0.5;
      const confidence = is_fractured ? prob : (1 - prob);

      const bodyIdx = bodyLogits.indexOf(Math.max(...bodyLogits));
      const bodyPart = BODY_PARTS[bodyIdx];

      const now = Date.now();
      const newResult = {
        id: now,
        timestamp: now,
        is_fractured,
        confidence: (confidence * 100).toFixed(2) + '%',
        confidenceRaw: parseFloat((confidence * 100).toFixed(2)),
        body_part: bodyPart,
        created_at: new Date(now).toLocaleString(),
        filename: selectedFile.name
      };

      setResult({ prediction: newResult });

      // Save to history
      const currentHistory = await localforage.getItem('history') || [];
      const updatedHistory = [newResult, ...currentHistory];
      await localforage.setItem('history', updatedHistory);
      setHistory(updatedHistory);

      // Compute model-based occlusion sensitivity heatmap
      computeGradCam(preview, is_fractured, prob);

    } catch (err) {
      setError('Inference failed. Check image format.');
    } finally {
      setLoading(false);
    }
  };

  // Delete single history item
  const deleteHistoryItem = async (id) => {
    if (isAnalyzing) return;
    const updated = history.filter(h => h.id !== id);
    await localforage.setItem('history', updated);
    setHistory(updated);
  };

  // Clear all history
  const clearAllHistory = async () => {
    if (isAnalyzing) return;
    await localforage.clear();
    setHistory([]);
  };

  const filteredHistory = filterHistory(history, historyFilter);

  // ---- Animations ----
  const cardVariants = {
    hidden: { opacity: 0, y: 30, scale: 0.97 },
    visible: { opacity: 1, y: 0, scale: 1, transition: { duration: 0.45, ease: 'easeOut' } },
    exit: { opacity: 0, y: -20, scale: 0.97, transition: { duration: 0.25 } }
  };

  const itemVariants = {
    hidden: { opacity: 0, x: -20 },
    visible: (i) => ({ opacity: 1, x: 0, transition: { delay: i * 0.06, duration: 0.35 } }),
    exit: { opacity: 0, x: 20, transition: { duration: 0.2 } }
  };

  // Removed pulseVariants to fix "blinking" effect

  // --- Components ---
  const AnalysisOverlay = () => (
    <motion.div
      className="analysis-overlay"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
    >
      <div className="analysis-card">
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
        >
          <Activity size={48} color="var(--primary)" style={{ opacity: 0.8 }} />
        </motion.div>
        <h2 style={{ marginTop: '1.5rem', marginBottom: '0.5rem' }}>AI Processing...</h2>
        <div className="confidence-bar" style={{ height: '8px', margin: '1.5rem 0' }}>
          <motion.div
            className="fill-success"
            initial={{ width: 0 }}
            animate={{ width: `${gradCamProgress || 10}%` }}
            transition={{ duration: 0.5 }}
            style={{ height: '100%', borderRadius: '4px' }}
          />
        </div>
        <p className="analysis-msg">
          {gradCamProgress > 0
            ? `Generating Clinical Heatmap: ${gradCamProgress}%`
            : 'Analyzing X-Ray patterns...'}
        </p>
        <div className="analysis-wait">
          <Clock size={14} style={{ marginBottom: '-2px', marginRight: '4px' }} />
          <strong>Due to accurate results, it takes time.</strong><br />
          Please wait approximately 1 minute.
        </div>
      </div>
    </motion.div>
  );

  const BottomNav = () => (
    <div className="bottom-nav">
      <button
        className={`bottom-nav-item ${view === 'dashboard' ? 'active' : ''}`}
        onClick={() => setView('dashboard')}
      >
        <Zap size={20} />
        <span>Scan</span>
      </button>
      <button
        className={`bottom-nav-item ${view === 'history' ? 'active' : ''}`}
        onClick={() => { setView(v => 'history'); fetchHistory(); }}
      >
        <Clock size={20} />
        <span>History</span>
      </button>
    </div>
  );

  return (
    <div className="container">
      {/* === HEADER === */}
      <motion.header
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
      >
        <div className="logo">
          <div>
            <Brain size={30} color="#818cf8" />
          </div>
          <span>Bone AI Sol</span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          {!modelLoaded && (
            <div className="glass-pill" style={{ color: 'orange' }}>
              <Loader2 size={12} className="animate-spin" /> Load
            </div>
          )}
          {modelLoaded && (
            <div className="glass-pill" style={{ color: 'var(--success)' }}>
              <Zap size={12} /> Ready
            </div>
          )}
        </div>
      </motion.header>

      {/* === MAIN === */}
      <main style={{ paddingBottom: '80px' }}>
        <AnimatePresence mode="wait">

          {/* ===== DASHBOARD VIEW ===== */}
          {view === 'dashboard' && (
            <motion.div
              key="dashboard"
              variants={cardVariants}
              initial="hidden"
              animate="visible"
              exit="exit"
              className="dashboard-grid"
            >
              {/* Upload Card */}
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '1rem' }}>
                  <h3>X-Ray Scanner</h3>
                  <div className="glass-pill" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <ZapOff size={12} /> Offline
                  </div>
                </div>

                {/* Image Tabs (Original / Grad-CAM) */}
                {preview && (
                  <div className="tab-bar">
                    <button
                      className={`tab-btn ${activeTab === 'original' ? 'tab-active' : ''}`}
                      onClick={() => setActiveTab('original')}
                    >
                      <ImageIcon size={14} /> Original
                    </button>
                    <button
                      className={`tab-btn ${activeTab === 'gradcam' ? 'tab-active' : ''}`}
                      onClick={() => setActiveTab('gradcam')}
                      disabled={!gradCamUrl}
                    >
                      <Flame size={14} />
                      Grad-CAM
                      {!gradCamUrl && result && gradCamProgress < 100 && (
                        <span style={{ marginLeft: 4, fontSize: '0.7rem', opacity: 0.8 }}>{gradCamProgress}%</span>
                      )}
                    </button>
                  </div>
                )}

                <div
                  className="upload-area"
                  onClick={() => document.getElementById('fileInput').click()}
                  style={{ minHeight: '280px', position: 'relative' }}
                >
                  <input
                    type="file"
                    id="fileInput"
                    hidden
                    onChange={onFileChange}
                    accept="image/*"
                  />

                  <AnimatePresence mode="wait">
                    {preview ? (
                      <div
                        key={activeTab}
                        style={{ position: 'relative', width: '100%' }}
                        onClick={e => e.stopPropagation()}
                      >
                        <img
                          src={activeTab === 'gradcam' && gradCamUrl ? gradCamUrl : preview}
                          alt={activeTab === 'gradcam' ? 'Grad-CAM Heatmap' : 'X-ray Preview'}
                          className="image-preview"
                        />
                        {activeTab === 'gradcam' && gradCamUrl && (
                          <div className="gradcam-label">
                            <Flame size={13} /> Grad-CAM Heatmap
                          </div>
                        )}
                        <div
                          className="reupload-overlay"
                          onClick={() => document.getElementById('fileInput').click()}
                        >
                          <Upload size={18} /> Change Image
                        </div>
                      </div>
                    ) : (
                      <div
                        key="empty"
                        style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem' }}
                      >
                        <ImageIcon size={52} color="var(--text-muted)" />
                        <p style={{ color: 'var(--text-muted)' }}>Tap to Capture or Upload X-Ray</p>
                      </div>
                    )}
                  </AnimatePresence>
                </div>

                <div style={{ marginTop: '1.5rem' }}>
                  <motion.button
                    className="btn btn-primary"
                    onClick={onRunInference}
                    disabled={!selectedFile || isAnalyzing}
                    whileHover={{ scale: 1.02 }}
                    whileTap={{ scale: 0.98 }}
                    style={{ width: '100%', justifyContent: 'center', opacity: isAnalyzing ? 0.7 : 1 }}
                  >
                    {isAnalyzing ? (
                      <>
                        <Loader2 size={18} className="animate-spin" />
                        <span>Preparing Analysis…</span>
                      </>
                    ) : (
                      <>
                        <ShieldCheck size={18} />
                        <span>Run AI Analysis</span>
                      </>
                    )}
                  </motion.button>
                </div>

                {error && (
                  <motion.div
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    style={{ marginTop: '1rem', color: 'var(--danger)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}
                  >
                    <AlertCircle size={18} />
                    <span>{error}</span>
                  </motion.div>
                )}
              </div>

              {/* Result Card */}
              <AnimatePresence>
                {result && (
                  <motion.div
                    key="result"
                    variants={cardVariants}
                    initial="hidden"
                    animate="visible"
                    exit="exit"
                    className="card"
                  >
                    <h3 style={{ marginBottom: '1.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <Activity size={20} color="var(--primary)" />
                      Analysis Result
                    </h3>

                    <div className="result-card">
                      {/* Status */}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span
                          className={`status-badge ${result.prediction.is_fractured ? 'status-fractured' : 'status-normal'}`}
                        >
                          {result.prediction.is_fractured
                            ? <><XCircle size={14} /> Fracture Detected</>
                            : <><CheckCircle2 size={14} /> Normal</>}
                        </span>
                        <span className="glass-pill">{result.prediction.body_part}</span>
                      </div>

                      {/* Confidence */}
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
                          <span style={{ color: 'var(--text-muted)' }}>Confidence</span>
                          <span style={{ fontWeight: 700 }}>{result.prediction.confidence}</span>
                        </div>
                        <div className="confidence-bar">
                          <motion.div
                            className={`confidence-fill ${result.prediction.is_fractured ? 'fill-danger' : 'fill-success'}`}
                            initial={{ width: 0 }}
                            animate={{ width: result.prediction.confidence }}
                            transition={{ duration: 1.2, ease: 'easeOut' }}
                          />
                        </div>
                      </div>

                      {/* Grad-CAM CTA */}
                      <div className="gradcam-cta">
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <Flame size={18} color="#f97316" />
                          <strong style={{ fontSize: '0.9rem' }}>Grad-CAM Heatmap</strong>
                        </div>
                        <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.3rem' }}>
                          {gradCamUrl
                            ? 'Model-based activation map generated. Highlighted regions show where the AI focused its prediction.'
                            : `Running occlusion analysis… ${gradCamProgress}%`}
                        </p>
                        {!gradCamUrl && gradCamProgress > 0 && gradCamProgress < 100 && (
                          <div className="confidence-bar" style={{ marginTop: '0.5rem' }}>
                            <motion.div
                              className="fill-success"
                              style={{ width: `${gradCamProgress}%`, height: '100%', borderRadius: '4px', transition: 'width 0.3s' }}
                            />
                          </div>
                        )}
                        {gradCamUrl && (
                          <motion.button
                            className="btn btn-outline"
                            style={{ marginTop: '0.75rem', width: '100%', justifyContent: 'center' }}
                            onClick={() => { setActiveTab('gradcam'); }}
                            whileTap={{ scale: 0.97 }}
                          >
                            <Flame size={15} /> View Grad-CAM
                          </motion.button>
                        )}
                      </div>

                      {/* AI Summary */}
                      <div style={{ padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '0.75rem' }}>
                        <h4 style={{ marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <Thermometer size={18} color="var(--primary)" />
                          AI Summary
                        </h4>
                        <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                          100% on-device analysis. No data leaves your device.
                          {result.prediction.is_fractured
                            ? ' Potential bone discontinuity detected. Consult a radiologist.'
                            : ' No abnormalities detected in the scan.'}
                        </p>
                      </div>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>
          )}

          {/* ===== HISTORY VIEW ===== */}
          {view === 'history' && (
            <motion.div
              key="history"
              variants={cardVariants}
              initial="hidden"
              animate="visible"
              exit="exit"
              className="card"
            >
              {/* Header */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
                <h2 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <Clock size={22} color="var(--primary)" /> Local History
                </h2>
                <button
                  className="btn btn-danger-outline"
                  onClick={clearAllHistory}
                  style={{ fontSize: '0.8rem', padding: '0.4rem 0.9rem' }}
                >
                  <Trash2 size={14} /> Clear All
                </button>
              </div>

              {/* Filter Bar */}
              <div className="filter-bar">
                <Filter size={15} style={{ color: 'var(--text-muted)' }} />
                {FILTER_OPTIONS.map(opt => (
                  <button
                    key={opt.value}
                    className={`filter-btn ${historyFilter === opt.value ? 'filter-active' : ''}`}
                    onClick={() => setHistoryFilter(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              {/* Items */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', marginTop: '1rem' }}>
                <AnimatePresence>
                  {filteredHistory.length > 0 ? filteredHistory.map((item, i) => (
                    <motion.div
                      key={item.id}
                      custom={i}
                      variants={itemVariants}
                      initial="hidden"
                      animate="visible"
                      exit="exit"
                      layout
                      className={`history-item ${item.is_fractured ? 'history-fractured' : 'history-normal'}`}
                    >
                      <div style={{ flex: 1 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                          <span style={{ fontWeight: 700 }}>{item.body_part}</span>
                          <span className={`status-badge ${item.is_fractured ? 'status-fractured' : 'status-normal'}`}
                            style={{ transform: 'scale(0.82)', transformOrigin: 'right', margin: 0 }}>
                            {item.is_fractured ? 'Fracture' : 'Normal'}
                          </span>
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                          <span>{item.created_at}</span>
                          <span>{item.confidence} confidence</span>
                        </div>
                        {item.filename && (
                          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '0.2rem', opacity: 0.7 }}>
                            📄 {item.filename}
                          </div>
                        )}
                      </div>
                      {/* Delete single item */}
                      <motion.button
                        className="delete-btn"
                        onClick={() => deleteHistoryItem(item.id)}
                        whileTap={{ scale: 0.9 }}
                        whileHover={{ scale: 1.1 }}
                        title="Delete this record"
                      >
                        <Trash2 size={15} />
                      </motion.button>
                    </motion.div>
                  )) : (
                    <motion.div
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      style={{ textAlign: 'center', padding: '3rem', color: 'var(--text-muted)' }}
                    >
                      <Clock size={40} style={{ opacity: 0.3, margin: '0 auto 1rem' }} />
                      <p>No records in this period.</p>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </motion.div>
          )}

        </AnimatePresence>
      </main>

      <BottomNav />
      <AnimatePresence>
        {isAnalyzing && <AnalysisOverlay />}
      </AnimatePresence>
    </div>
  );
}

export default App;
