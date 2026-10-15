import { useEffect, useRef, useState } from 'react'
import {
  Activity, ArrowLeft, Camera, CheckCircle2, ChevronRight, CircleAlert,
  ImagePlus, RotateCcw, ShieldCheck, Upload, X, Zap
} from 'lucide-react'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '')

export default function App() {
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const fileRef = useRef(null)
  const [screen, setScreen] = useState('capture')
  const [cameraError, setCameraError] = useState('')
  const [cameraReady, setCameraReady] = useState(false)
  const [busy, setBusy] = useState(false)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [apiError, setApiError] = useState('')
  const [sourceName, setSourceName] = useState('Camera capture')

  useEffect(() => {
    startCamera()
    return stopCamera
    // Start camera once on mount; user can retry with the button.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  async function startCamera() {
    setCameraError('')
    setCameraReady(false)
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Camera access is unavailable in this browser context. Use HTTPS or upload an image instead.')
      return
    }
    try {
      stopCamera()
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 } }
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraReady(true)
    } catch (err) {
      const messages = {
        NotAllowedError: 'Camera permission was denied. Allow camera access in your browser settings, or upload an image.',
        NotFoundError: 'No camera was found. You can upload an image instead.',
        NotReadableError: 'The camera may be in use by another app. Close it and try again.'
      }
      setCameraError(messages[err.name] || 'Could not start the camera. Check browser permissions or upload an image.')
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach(track => track.stop())
    streamRef.current = null
  }

  function capturePhoto() {
    const video = videoRef.current
    if (!video || !video.videoWidth || !video.videoHeight) {
      setCameraError('The camera is still starting. Please wait a moment and try again.')
      return
    }
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    const data = canvas.toDataURL('image/jpeg', 0.94)
    setPreview(data)
    setSourceName('Camera capture')
    setApiError('')
    stopCamera()
    setScreen('review')
  }

  function handleFile(event) {
    const file = event.target.files?.[0]
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setApiError('Choose an image file such as JPEG or PNG.')
      return
    }
    if (file.size > 12 * 1024 * 1024) {
      setApiError('This image is larger than 12 MB. Choose a smaller image.')
      return
    }
    setPreview(URL.createObjectURL(file))
    setSourceName(file.name)
    setApiError('')
    stopCamera()
    setScreen('review')
    event.target.value = ''
  }

  async function analyze() {
    if (!preview || busy) return
    setBusy(true)
    setApiError('')
    try {
      const blob = await (await fetch(preview)).blob()
      const form = new FormData()
      form.append('file', blob, sourceName === 'Camera capture' ? 'knotorious-capture.jpg' : sourceName)
      const response = await fetch(`${API_BASE}/predict`, { method: 'POST', body: form })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`)
      setResult(data)
      setScreen('result')
    } catch (err) {
      setApiError(err.message || 'Could not connect to the classification service.')
    } finally {
      setBusy(false)
    }
  }

  function retake() {
    setPreview('')
    setResult(null)
    setApiError('')
    setScreen('capture')
    startCamera()
  }

  function chooseUpload() {
    fileRef.current?.click()
  }

  const isTight = result?.label === 'Tight'
  const confidence = result ? Math.round(result.confidence * 1000) / 10 : 0

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><Activity size={23} strokeWidth={2.4} /></div>
          <div>
            <div className="brand-name">KNOTORIOUS</div>
            <div className="brand-subtitle">SUTURE KNOT ASSESSMENT</div>
          </div>
        </div>
        <div className="prototype-pill"><span /> PROTOTYPE</div>
      </header>

      <main className="main-content">
        <div className="page-heading">
          <div className="eyebrow"><span className="eyebrow-line" /> IMAGE CLASSIFICATION</div>
          <h1>{screen === 'result' ? 'Assessment result' : screen === 'review' ? 'Review your image' : 'Capture the knot'}</h1>
          <p>{screen === 'result'
            ? 'Review the model output for this image.'
            : screen === 'review'
              ? 'Make sure the knot is visible and in focus before analysis.'
              : 'Position the suture knot in the guide, then take a photo.'}</p>
        </div>

        {screen === 'capture' && (
          <section className="workspace">
            <div className="camera-card">
              <div className="card-topline">
                <div><span className="live-dot" /> CAMERA PREVIEW</div>
                <span className="small-chip">REAR CAMERA PREFERRED</span>
              </div>
              <div className="camera-stage">
                <video ref={videoRef} className={`camera-video ${cameraReady ? 'visible' : ''}`} autoPlay muted playsInline />
                {!cameraReady && <div className="camera-placeholder">
                  <div className="placeholder-icon"><Camera size={30} /></div>
                  <strong>{cameraError ? 'Camera unavailable' : 'Starting camera…'}</strong>
                  <span>{cameraError || 'Please allow camera access when prompted.'}</span>
                </div>}
                {cameraReady && <div className="frame-guide" aria-hidden="true">
                  <i className="corner tl" /><i className="corner tr" /><i className="corner bl" /><i className="corner br" />
                  <div className="guide-label">CENTER KNOT HERE</div>
                </div>}
                <div className="camera-status"><span className={cameraReady ? 'status-dot ready' : 'status-dot'} />{cameraReady ? 'Camera ready' : 'Waiting for camera'}</div>
              </div>
              <div className="camera-actions">
                <button className="primary-button" onClick={capturePhoto} disabled={!cameraReady}>
                  <Camera size={19} /> Capture image <ChevronRight size={17} />
                </button>
                <button className="secondary-button" onClick={chooseUpload}><ImagePlus size={18} /> Upload image</button>
                <input ref={fileRef} type="file" accept="image/*" className="visually-hidden" onChange={handleFile} />
              </div>
              {cameraError && <div className="inline-alert"><CircleAlert size={17} />{cameraError}</div>}
              <button className="text-button retry-button" onClick={startCamera}><RotateCcw size={15} /> Retry camera</button>
            </div>
            <aside className="guidance-card">
              <div className="guidance-icon"><Zap size={20} /></div>
              <h2>For a useful image</h2>
              <ul>
                <li><span>01</span><div><strong>Center the knot</strong><p>Keep the knot inside the framing guides.</p></div></li>
                <li><span>02</span><div><strong>Use clear lighting</strong><p>Avoid glare, heavy shadows, and blur.</p></div></li>
                <li><span>03</span><div><strong>Keep the scene focused</strong><p>Make the knot and suture strands easy to see.</p></div></li>
              </ul>
              <div className="privacy-note"><ShieldCheck size={17} /><p>Images are sent to the configured model API for analysis. Use only appropriate, non-identifying test images.</p></div>
            </aside>
          </section>
        )}

        {screen === 'review' && (
          <section className="review-layout">
            <div className="preview-card">
              <div className="card-topline"><div>IMAGE PREVIEW</div><span className="small-chip">READY TO ANALYZE</span></div>
              <div className="review-image-wrap"><img src={preview} alt="Captured knot for review" /></div>
              <div className="file-label"><ImagePlus size={16} /><span>{sourceName}</span></div>
            </div>
            <div className="review-panel">
              <div className="step-number">STEP 02 / 02</div>
              <h2>Ready for analysis?</h2>
              <p>Check that the knot is clearly visible. The model will classify this image as Loose or Tight.</p>
              <button className="primary-button full" onClick={analyze} disabled={busy}>
                {busy ? <span className="spinner" /> : <Activity size={18} />}
                {busy ? 'Analyzing image…' : 'Analyze knot'}
                {!busy && <ChevronRight size={17} />}
              </button>
              <button className="secondary-button full" onClick={retake} disabled={busy}><ArrowLeft size={17} /> Retake image</button>
              {apiError && <div className="inline-alert"><CircleAlert size={17} />{apiError}</div>}
              <div className="notice"><ShieldCheck size={17} /><span>Experimental model output. Not a clinical determination of knot safety.</span></div>
            </div>
          </section>
        )}

        {screen === 'result' && result && (
          <section className="result-layout">
            <div className="result-card">
              <div className="result-card-header"><span>MODEL CLASSIFICATION</span><span className="small-chip">COMPLETE</span></div>
              <div className="result-image"><img src={preview} alt="Analyzed suture knot" /></div>
              <div className={`result-verdict ${isTight ? 'tight' : 'loose'}`}>
                <div className="verdict-icon">{isTight ? <CheckCircle2 size={27} /> : <CircleAlert size={27} />}</div>
                <div><div className="verdict-kicker">PREDICTED CLASS</div><h2>Knot is {result.label}</h2></div>
                <span className="class-chip">CLASS {result.class_id}</span>
              </div>
              <div className="confidence-section">
                <div className="confidence-top"><span>Model confidence</span><strong>{confidence.toFixed(1)}%</strong></div>
                <div className="confidence-track"><div className={`confidence-fill ${isTight ? 'tight' : 'loose'}`} style={{ width: `${confidence}%` }} /></div>
                <div className="probability-grid">
                  <div><span>Loose</span><strong>{(result.probabilities.Loose * 100).toFixed(1)}%</strong></div>
                  <div><span>Tight</span><strong>{(result.probabilities.Tight * 100).toFixed(1)}%</strong></div>
                </div>
              </div>
              <div className="result-disclaimer"><ShieldCheck size={17} /><p>Model confidence is not a validated probability of clinical safety. Do not use this prototype to make clinical decisions.</p></div>
            </div>
            <aside className="result-side">
              <div className="result-side-icon"><Activity size={22} /></div>
              <div className="step-number">ASSESSMENT SUMMARY</div>
              <h2>Image analyzed</h2>
              <p>The prediction is generated by your trained ResNet-50 model using the configured image preprocessing.</p>
              <div className="summary-row"><span>Input</span><strong>{sourceName}</strong></div>
              <div className="summary-row"><span>Image transform</span><strong>224 × 224</strong></div>
              <div className="summary-row"><span>Classifier</span><strong>ResNet-50</strong></div>
              <button className="primary-button full" onClick={retake}><Camera size={18} /> Analyze another image</button>
              <button className="secondary-button full" onClick={() => { setScreen('review'); setApiError('') }}><ArrowLeft size={17} /> Back to image</button>
            </aside>
          </section>
        )}

        <footer className="page-footer">
          <div><ShieldCheck size={16} /> <span>Research prototype · Not for clinical use</span></div>
          <span>KNOTORIOUS WEB v0.1</span>
        </footer>
      </main>
      <div className="bottom-accent" />
    </div>
  )
}
