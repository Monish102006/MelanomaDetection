import { useCallback, useRef, useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useToast } from '../components/Toast';
import { useAuth } from '../components/AuthContext';
import { useNotification } from '../components/NotificationContext';

const PRIVILEGED_ROLES = new Set(['researcher', 'practitioner', 'admin']);

const MAX_BYTES = 10 * 1024 * 1024;
const MAX_MB = 10;
const TYPES = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp']);
const EXTENSIONS = new Set(['.jpeg', '.jpg', '.png', '.webp']);

const ANALYSIS_STEPS = [
  { id: 'upload', label: 'Image uploaded' },
  { id: 'preprocess', label: 'Image preprocessing' },
  { id: 'ai', label: 'AI analysis' },
  { id: 'report', label: 'Generating report' },
];

const BODY_LOCATIONS = ['Face', 'Arm', 'Leg', 'Back', 'Chest', 'Other'];

const SCALE_OPTIONS = [
  { id: 'none', label: 'None', icon: 'fa-ban', desc: 'No scale object (Diameter D returned in pixels; excluded from fusion score)' },
  { id: 'line', label: 'Black Line', icon: 'fa-pen-clip', desc: 'Drawn line on skin with known length in mm' },
  { id: 'ruler', label: 'Metric Ruler', icon: 'fa-ruler', desc: 'Detects repeated 1 mm ruler tick marks' },
  { id: 'circle', label: 'Coin / Sticker', icon: 'fa-circle-dot', desc: 'Circular reference of standard dimension' },
  { id: 'auto', label: 'Auto-Detect', icon: 'fa-wand-magic-sparkles', desc: 'Measures visible 1 mm scale marks automatically' },
];

const COIN_REFERENCES = [
  { key: 'us_penny', label: 'US Penny (19.05 mm)' },
  { key: 'us_quarter', label: 'US Quarter (24.26 mm)' },
  { key: 'us_dime', label: 'US Dime (17.91 mm)' },
  { key: 'euro_1', label: '1 Euro (23.25 mm)' },
  { key: 'euro_2', label: '2 Euro (25.75 mm)' },
  { key: 'inr_1', label: '1 INR Coin (21.50 mm)' },
  { key: 'inr_2', label: '2 INR Coin (25.00 mm)' },
  { key: 'inr_5', label: '5 INR Coin (23.00 mm)' },
  { key: 'gbp_1', label: 'GBP £1 (22.50 mm)' },
  { key: 'gbp_1p', label: 'GBP 1p (20.30 mm)' },
  { key: 'sticker_20mm', label: '20 mm Calibration Sticker' },
  { key: 'sticker_25mm', label: '25 mm Calibration Sticker' },
];

function validateFile(file) {
  const extension = `.${file.name.split('.').pop()?.toLowerCase()}`;
  if (!TYPES.has(file.type) || !EXTENSIONS.has(extension)) {
    return 'Unsupported image format. Please upload a JPG, JPEG, PNG, or WEBP file.';
  }
  if (file.size > MAX_BYTES) {
    return `Image file is too large. Please upload an image under ${MAX_MB} MB.`;
  }
  return null;
}

function decodeImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      const ratio = Math.max(image.width / image.height, image.height / image.width);
      if (image.width < 32 || image.height < 32) {
        reject(new Error('Image resolution is too small (< 32px). Please upload a valid photo.'));
      } else if (ratio > 4) {
        reject(new Error('The image aspect ratio is too extreme. Please upload a centered photo.'));
      } else {
        resolve();
      }
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('The selected file could not be read as an image.'));
    };
    image.src = url;
  });
}

function TimelineInput({ value, onChange, idPrefix, label = 'Image timeline', primary = false }) {
  const current = value || { mode: primary ? 'now' : '', date: '', amount: '' };
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
      <label htmlFor={`${idPrefix}-mode`} style={{ fontSize: '12px', color: 'var(--text-muted)', fontWeight: 500 }}>
        {label}:
      </label>
      <select
        id={`${idPrefix}-mode`}
        className="form-input-clean"
        value={current.mode}
        aria-required={!primary}
        onChange={(e) => onChange({ ...current, mode: e.target.value, date: '', amount: '' })}
        style={{ fontSize: '12px', padding: '4px 8px', width: 'auto', minWidth: '150px' }}
      >
        {primary
          ? <option value="now">Current time (default)</option>
          : <option value="" disabled>Choose timeline or skip</option>}
        {!primary && <option value="skip">Skip timeline (unknown date)</option>}
        <option value="date">Exact date</option>
        <option value="months">Months ago</option>
        <option value="years">Years ago</option>
      </select>
      {current.mode === 'date' && (
        <input
          id={`${idPrefix}-date`}
          type="date"
          max={new Date().toISOString().split('T')[0]}
          className="form-input-clean"
          value={current.date || ''}
          aria-label={`${label}: exact date`}
          onChange={(e) => onChange({ ...current, date: e.target.value })}
          style={{ fontSize: '12px', padding: '4px 8px', width: 'auto' }}
        />
      )}
      {(current.mode === 'months' || current.mode === 'years') && (
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <input
            id={`${idPrefix}-amount`}
            type="number"
            min="0"
            max={current.mode === 'years' ? '100' : '1200'}
            step={current.mode === 'years' ? '0.1' : '0.5'}
            className="form-input-clean"
            placeholder={current.mode === 'months' ? 'e.g. 6' : 'e.g. 1.5'}
            value={current.amount ?? ''}
            aria-label={`${label}: ${current.mode} ago`}
            onChange={(e) => onChange({ ...current, amount: e.target.value })}
            style={{ fontSize: '12px', padding: '4px 8px', width: '92px' }}
          />
          <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
            {current.mode === 'months' ? 'month(s) ago' : 'year(s) ago'}
          </span>
        </div>
      )}
    </div>
  );
}

function serializeTimeline(tl) {
  if (!tl || !tl.mode) return null;
  if (tl.mode === 'now' || tl.mode === 'skip') return { mode: tl.mode };
  if (tl.mode === 'date') {
    return tl.date ? { mode: 'date', value: tl.date } : null;
  }
  if (tl.mode === 'months' || tl.mode === 'years') {
    const num = parseFloat(tl.amount);
    if (!Number.isFinite(num) || num < 0 || num > (tl.mode === 'years' ? 100 : 1200)) return null;
    return { mode: tl.mode, value: num };
  }
  return null;
}

export default function Upload({ onAnalysisComplete, onNavigate }) {
  const showToast = useToast();
  const { token, user } = useAuth();
  const { startReportRunning, setReportCompleted, setReportFailed } = useNotification();
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const historicalInputRef = useRef(null);
  const patientIdRef = useRef('');

  const isPrivileged = PRIVILEGED_ROLES.has(user?.role);
  const isTestAccount = Boolean(user?.is_test_account);

  // Gate: user must acknowledge instructions before they can upload
  const [instructionsAcknowledged, setInstructionsAcknowledged] = useState(false);

  // Patient fields — only used for privileged roles
  const [patientId, setPatientId] = useState('');
  const [patientName, setPatientName] = useState('');
  const [patientError, setPatientError] = useState(null);
  const [existingPatients, setExistingPatients] = useState([]);
  const [patientAutofilled, setPatientAutofilled] = useState(false);
  const [patientHistoryVisits, setPatientHistoryVisits] = useState([]);
  const [loadingPatientHistory, setLoadingPatientHistory] = useState(false);

  // Load practitioner's existing patients for instant name auto-fill
  useEffect(() => {
    if (token && isPrivileged) {
      fetch('/api/patients', { headers: { Authorization: `Bearer ${token}` } })
        .then((res) => (res.ok ? res.json() : []))
        .then((data) => {
          if (Array.isArray(data)) {
            setExistingPatients(data);
          }
        })
        .catch((err) => console.warn('Could not load existing patients for auto-fill', err));
    }
  }, [token, isPrivileged]);

  // Fetch previous visits for the specific patient ID entered
  const fetchPatientHistory = useCallback(async (pid) => {
    const trimmed = (pid || '').trim();
    if (!trimmed || !token) {
      setPatientHistoryVisits([]);
      setLoadingPatientHistory(false);
      return;
    }
    setLoadingPatientHistory(true);
    try {
      const res = await fetch(`/api/patients/${encodeURIComponent(trimmed)}/history`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.ok) {
        const data = await res.json();
        setPatientHistoryVisits(Array.isArray(data) ? data : []);
      } else {
        setPatientHistoryVisits([]);
      }
    } catch (err) {
      console.warn('Could not load patient history preview', err);
      setPatientHistoryVisits([]);
    } finally {
      setLoadingPatientHistory(false);
    }
  }, [token]);

  // Automatically fetch visit history preview when patientId changes
  useEffect(() => {
    const trimmed = patientId.trim();
    if (!trimmed || !token || !isPrivileged) {
      setPatientHistoryVisits([]);
      setLoadingPatientHistory(false);
      return;
    }
    const timer = setTimeout(() => {
      fetchPatientHistory(trimmed);
    }, 250);
    return () => clearTimeout(timer);
  }, [patientId, token, isPrivileged, fetchPatientHistory]);

  // When doctor types or selects a patient ID, auto-fill the full name
  const handlePatientIdChange = (rawId) => {
    const trimmed = rawId.trim();
    if (trimmed !== patientIdRef.current) {
      setHistoricalFiles((prev) => {
        prev.forEach((item) => item?.preview && URL.revokeObjectURL(item.preview));
        return [];
      });
      setNotes('');
      if (historicalInputRef.current) historicalInputRef.current.value = '';
    }
    patientIdRef.current = trimmed;
    setPatientId(rawId);
    setPatientError(null);
    const matched = existingPatients.find(
      (p) => p.patient_id.toLowerCase() === trimmed.toLowerCase()
    );
    if (matched && matched.patient_name) {
      setPatientName(matched.patient_name);
      setPatientAutofilled(true);
    } else {
      setPatientName('');
      setPatientAutofilled(false);
    }
  };

  // On blur, query remote lookup endpoint if not already matched
  const handlePatientIdBlur = async () => {
    const trimmed = patientId.trim();
    if (!trimmed || !token) return;
    try {
      const res = await fetch(`/api/patients/${encodeURIComponent(trimmed)}/lookup`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.ok) {
        const data = await res.json();
        if (patientIdRef.current === trimmed && data.found && data.patient_name) {
          setPatientName(data.patient_name);
          setPatientAutofilled(true);
        }
      }
    } catch {
      // fallback silently
    }
    fetchPatientHistory(trimmed);
  };

  const selectExistingPatient = (patient) => {
    handlePatientIdChange(patient.patient_id);
    setPatientName(patient.patient_name);
    setPatientAutofilled(true);
    setPatientError(null);
    fetchPatientHistory(patient.patient_id);
  };

  const [file, setFile] = useState(null);
  const [primaryTimeline, setPrimaryTimeline] = useState({ mode: 'now', date: '', amount: '' });
  const [historicalFiles, setHistoricalFiles] = useState([]);
  const [preview, setPreview] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState(null);

  // Workflow states: 'idle' | 'analyzing' | 'complete'
  const [workflowState, setWorkflowState] = useState('idle');
  const [currentStepIndex, setCurrentStepIndex] = useState(0);
  const [completedAnalysis, setCompletedAnalysis] = useState(null);

  // Optional contextual location
  const [lesionLocation, setLesionLocation] = useState('Arm');
  const [notes, setNotes] = useState('');

  // Scale reference state: default is 'auto' (YOLO-assisted auto-detect)
  const [scaleMethod, setScaleMethod] = useState('auto');
  const [lineLengthMm, setLineLengthMm] = useState('');
  const [coinKey, setCoinKey] = useState('us_penny');

  // Doctor-entered diameter override (privileged users only, used when no calibration is available)
  const [doctorDiameterMm, setDoctorDiameterMm] = useState('');

  const selectFile = useCallback(async (candidate) => {
    if (!candidate) return;
    const validationError = validateFile(candidate);
    if (validationError) {
      setError(validationError);
      return;
    }
    try {
      await decodeImage(candidate);
      if (preview) URL.revokeObjectURL(preview);
      setFile(candidate);
      setPreview(URL.createObjectURL(candidate));
      setError(null);
      setWorkflowState('idle');
      setCompletedAnalysis(null);
    } catch (decodeError) {
      setError(decodeError.message);
    }
  }, [preview]);

  const clearFile = () => {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPrimaryTimeline({ mode: 'now', date: '', amount: '' });
    setHistoricalFiles((prev) => {
      prev.forEach((item) => item?.preview && URL.revokeObjectURL(item.preview));
      return [];
    });
    setPreview(null);
    setError(null);
    setWorkflowState('idle');
    setCompletedAnalysis(null);
    if (inputRef.current) inputRef.current.value = '';
    if (historicalInputRef.current) historicalInputRef.current.value = '';
  };

  const startAnalysis = async () => {
    if (!file) {
      setError('Please select or drop a skin lesion image first.');
      return;
    }

    // Validate patient fields for privileged users
    if (isPrivileged && !isTestAccount) {
      if (!patientId.trim()) {
        setPatientError('Patient ID is required.');
        return;
      }
      if (!patientName.trim()) {
        setPatientError('Patient name is required.');
        return;
      }
    }
    setPatientError(null);

    if (!serializeTimeline(primaryTimeline)) {
      setError('Enter the primary image timeline or select Current time.');
      return;
    }
    const missingTimeline = historicalFiles.find(item => !serializeTimeline(item.timeline));
    if (missingTimeline) {
      setError(`${missingTimeline.file.name}: enter a timeline or explicitly choose Skip timeline.`);
      return;
    }

    setWorkflowState('analyzing');
    setCurrentStepIndex(0);
    setError(null);
    startReportRunning({
      patient_id: patientId.trim(),
      patient_name: patientName.trim(),
      imagePreview: preview,
      lesionLocation: lesionLocation,
      notes: notes,
    });

    // Step progression animation timer
    let stepTimer = window.setInterval(() => {
      setCurrentStepIndex((prev) => {
        if (prev < ANALYSIS_STEPS.length - 1) {
          return prev + 1;
        }
        return prev;
      });
    }, 1800);

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('scale_method', scaleMethod);
      if (scaleMethod === 'circle' && coinKey) {
        formData.append('scale_reference_key', coinKey);
      } else if (scaleMethod === 'line' && lineLengthMm && parseFloat(lineLengthMm) > 0) {
        formData.append('scale_reference_mm', parseFloat(lineLengthMm));
      }

      // Doctor-entered diameter override (privileged users only)
      if (isPrivileged && doctorDiameterMm && parseFloat(doctorDiameterMm) > 0) {
        formData.append('doctor_diameter_mm', parseFloat(doctorDiameterMm));
      }

      // Attach patient context for privileged users
      if (isPrivileged && patientId.trim()) {
        formData.append('patient_id', patientId.trim());
        formData.append('patient_name', patientName.trim());
      }

      // Pass user-described observed changes as clinical context for RAG
      if (notes && notes.trim()) {
        const clinicalCtx = {
          evolution: notes.trim(),
          notes: notes.trim(),
        };
        formData.append('clinical_context_json', JSON.stringify(clinicalCtx));
      }

      historicalFiles.forEach((item) => {
        formData.append('historical_files', item.file);
      });

      const currentTl = serializeTimeline(primaryTimeline);
      const histTls = historicalFiles.map((item) => serializeTimeline(item.timeline));
      formData.append('image_timelines_json', JSON.stringify({ current: currentTl, historical: histTls }));

      const result = await new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open('POST', '/api/analyze');
        request.responseType = 'json';
        if (token) {
          request.setRequestHeader('Authorization', `Bearer ${token}`);
        }

        request.onload = () => {
          const body = request.response || {};
          if (request.status >= 200 && request.status < 300) {
            if (body.status === 'failed' || body.status === 'image_quality_insufficient' || !body.diagnosis) {
              reject(new Error(body.message || 'The image could not be analyzed. Please upload a clear, focused photo of a skin lesion.'));
              return;
            }
            resolve(body);
          } else {
            reject(new Error(body.detail?.message || (typeof body.detail === 'string' ? body.detail : body.message) || 'The image could not be analyzed. Please try again.'));
          }
        };
        request.onerror = () => reject(new Error('The analysis service could not be reached. Please check the backend.'));
        request.send(formData);
      });

      window.clearInterval(stepTimer);
      setCurrentStepIndex(ANALYSIS_STEPS.length - 1);

      // Attach custom context for results
      result._customContext = {
        location: lesionLocation,
        notes: notes,
      };

      setCompletedAnalysis(result);
      setWorkflowState('complete');
      setReportCompleted(result);
      showToast('Skin check assessment completed.', 'success');
    } catch (requestError) {
      window.clearInterval(stepTimer);
      setWorkflowState('idle');
      setError(requestError.message);
      setReportFailed(requestError.message);
      showToast(requestError.message, 'error');
    }
  };

  const handleViewReport = () => {
    if (completedAnalysis) {
      if (onAnalysisComplete) {
        onAnalysisComplete(completedAnalysis);
      }
      navigate(`/results/${completedAnalysis.analysis_id}`);
    }
  };

  const handleDownloadReport = async () => {
    if (!completedAnalysis) return;
    showToast('Preparing your report...', 'info');

    try {
      if (completedAnalysis.report?.pdf_url) {
        const link = document.createElement('a');
        link.href = completedAnalysis.report.pdf_url;
        link.download = `MelaDetect_Report_${completedAnalysis.analysis_id?.substring(0, 8) || 'SkinCheck'}.pdf`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        showToast('Report downloaded successfully.', 'success');
        return;
      }

      // If not yet available in state, request dedicated on-demand /pdf endpoint
      const response = await fetch(`/api/analyses/${completedAnalysis.analysis_id}/pdf`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });
      if (response.ok) {
        const blob = await response.blob();
        const blobUrl = window.URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = blobUrl;
        link.download = `MelaDetect_Report_${completedAnalysis.analysis_id?.substring(0, 8) || 'SkinCheck'}.pdf`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        window.URL.revokeObjectURL(blobUrl);
        showToast('Report downloaded successfully.', 'success');
        return;
      }
      throw new Error('PDF unavailable');
    } catch {
      showToast("We couldn't generate the report right now. Please try viewing the report.", 'warning');
    }
  };

  // Helper for risk tiering in completion summary
  const getRiskDetails = (analysis) => {
    if (!analysis) return { label: 'Assessed', class: 'badge-low', confidence: 0 };
    const diag = analysis.diagnosis?.diagnosis;
    const isMelanoma = diag?.prediction === 'Melanoma';
    const conf = Math.round(diag?.confidence || 0);

    if (isMelanoma) {
      if (conf >= 80) return { label: 'High Risk', class: 'badge-high', confidence: conf };
      return { label: 'Moderate Risk', class: 'badge-moderate', confidence: conf };
    }
    if (conf < 65) return { label: 'Moderate Risk', class: 'badge-moderate', confidence: conf };
    return { label: 'Low Risk', class: 'badge-low', confidence: conf };
  };

  const riskDetails = completedAnalysis ? getRiskDetails(completedAnalysis) : null;

  if (!isPrivileged) {
    return (
      <div className="page-container" id="page-new-check">
        <div className="card" style={{ maxWidth: 640, margin: '48px auto', textAlign: 'center', padding: '48px 32px' }}>
          <div style={{ fontSize: 52, color: '#f59e0b', marginBottom: 20 }}>
            <i className="fas fa-user-lock"></i>
          </div>
          <h2 style={{ fontSize: 24, fontWeight: 700, marginBottom: 12 }}>Upload Access Restricted</h2>
          <p style={{ color: 'var(--text-secondary)', lineHeight: 1.6, marginBottom: 28 }}>
            Image upload and diagnostic assessment are restricted to medical practitioners and clinical researchers.
            All scans must be submitted on behalf of patients with their Patient ID and name.
          </p>
          <div style={{ display: 'flex', gap: 12, justifyContent: 'center' }}>
            <button type="button" className="btn btn-primary" onClick={() => navigate('/home')}>
              <i className="fas fa-home" aria-hidden="true" style={{ marginRight: 8 }}></i>
              Return to Home
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => navigate('/results')}>
              <i className="fas fa-clipboard-check" aria-hidden="true" style={{ marginRight: 8 }}></i>
              View Results
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="page-container" id="page-new-check">
      {/* Page Header */}
      <div className="page-header-clean">
        <h1 className="page-title-clean">
          {isPrivileged ? 'Upload Patient Image' : 'Start a Skin Check'}
        </h1>
        <p className="page-subtitle-clean">
          {isPrivileged
            ? 'Upload a dermoscopic image for a patient. Provide the patient ID and name for record-keeping and longitudinal tracking.'
            : 'Upload a clear image of the skin lesion you want to analyze.'}
        </p>
      </div>

      {/* â”€â”€ Step 1: Instructions Acknowledgment Gate â”€â”€ */}
      {!instructionsAcknowledged ? (
        <div className="instructions-gate-wrapper">
          <div className="card instructions-gate-card">
            <div className="instructions-gate-header">
              <div className="instructions-gate-icon" aria-hidden="true">
                <i className="fas fa-clipboard-list"></i>
              </div>
              <h2 className="instructions-gate-title">Before You Upload</h2>
              <p className="instructions-gate-subtitle">
                Please read the following guidelines carefully to ensure the most accurate AI analysis.
              </p>
            </div>

            <ul className="instructions-gate-list" aria-label="Image capture guidelines">
              <li className="instruction-gate-item">
                <div className="instruction-gate-num" aria-hidden="true">1</div>
                <div>
                  <strong>Use a clear, well-focused image</strong>
                  <p>Blurry or out-of-focus photos reduce analysis accuracy significantly.</p>
                </div>
              </li>
              <li className="instruction-gate-item">
                <div className="instruction-gate-num" aria-hidden="true">2</div>
                <div>
                  <strong>Ensure good, even lighting</strong>
                  <p>Natural daylight or a bright indoor light works best. Avoid dark or shadowy conditions.</p>
                </div>
              </li>
              <li className="instruction-gate-item">
                <div className="instruction-gate-num" aria-hidden="true">3</div>
                <div>
                  <strong>Keep the lesion fully visible in the frame</strong>
                  <p>The entire area of concern should be clearly visible and centered.</p>
                </div>
              </li>
              <li className="instruction-gate-item">
                <div className="instruction-gate-num" aria-hidden="true">4</div>
                <div>
                  <strong>Avoid shadows, reflections, or glare</strong>
                  <p>Position the camera to eliminate direct reflections from skin or lighting.</p>
                </div>
              </li>
              <li className="instruction-gate-item">
                <div className="instruction-gate-num" aria-hidden="true">5</div>
                <div>
                  <strong>Do not use filtered or edited images</strong>
                  <p>Only upload original, unprocessed photographs. Filters distort color analysis.</p>
                </div>
              </li>
              <li className="instruction-gate-item">
                <div className="instruction-gate-num" aria-hidden="true">6</div>
                <div>
                  <strong>Hold the camera parallel to the skin</strong>
                  <p>Shoot straight-on rather than at an angle for consistent results.</p>
                </div>
              </li>
              <li className="instruction-gate-item">
                <div className="instruction-gate-num" aria-hidden="true">7</div>
                <div>
                  <strong>Include only one main lesion when possible</strong>
                  <p>Isolating a single lesion yields the most precise risk assessment.</p>
                </div>
              </li>
            </ul>

            <div className="instructions-gate-specs">
              <i className="fas fa-image" aria-hidden="true"></i>
              <span>Accepted formats: JPG, JPEG, PNG, WEBP &nbsp;&middot;&nbsp; Max size: {MAX_MB} MB &nbsp;&middot;&nbsp; Min resolution: 256 &times; 256 px</span>
            </div>

            <div className="instructions-gate-disclaimer">
              <i className="fas fa-shield-alt" aria-hidden="true"></i>
              <p>MelaDetect AI provides AI-assisted risk assessment only and is <strong>not a substitute for professional medical diagnosis</strong>. Always consult a qualified healthcare professional for concerning lesions.</p>
            </div>

            <div className="instructions-gate-cta">
              <button
                type="button"
                className="btn btn-primary btn-lg instructions-acknowledge-btn"
                onClick={() => setInstructionsAcknowledged(true)}
              >
                <i className="fas fa-check-circle" aria-hidden="true"></i>
                <span>I Understand &mdash; Proceed to Upload</span>
              </button>
            </div>
          </div>
        </div>
      ) : (
        /* Step 2: Upload UI (shown after acknowledgment) */
        <div className="skin-check-grid">
          {/* LEFT COLUMN: Upload Card / Loading / Complete */}
          <div className="skin-check-main-col">
            {workflowState === 'idle' && (
              <div className="card upload-card-wrapper">
                {!preview ? (
                  /* Premium Dashed Upload Dropzone */
                  <div
                    className={`upload-dropzone-premium ${dragOver ? 'drag-active' : ''}`}
                    onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                    onDragLeave={() => setDragOver(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragOver(false);
                      if (e.dataTransfer.files?.[0]) selectFile(e.dataTransfer.files[0]);
                    }}
                    onClick={() => inputRef.current?.click()}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        inputRef.current?.click();
                      }
                    }}
                    aria-label="Upload skin lesion image by drag and drop or browsing"
                  >
                    <input
                      ref={inputRef}
                      type="file"
                      style={{ display: 'none' }}
                      accept=".jpeg,.jpg,.png,.webp,image/jpeg,image/png,image/webp"
                      onChange={(e) => {
                        if (e.target.files?.[0]) selectFile(e.target.files[0]);
                      }}
                    />

                    <div className="upload-icon-circle" aria-hidden="true">
                      <i className="fas fa-cloud-arrow-up"></i>
                    </div>

                    <h2 className="upload-prompt-title">Drag &amp; drop your image here</h2>
                    <p className="upload-prompt-or">or</p>
                    <button
                      type="button"
                      className="btn btn-outline upload-browse-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        inputRef.current?.click();
                      }}
                    >
                      Browse Image
                    </button>

                    <p className="upload-supported-text">
                      Supported formats: JPG, JPEG, PNG, WEBP (Max {MAX_MB} MB)
                    </p>
                  </div>
                ) : (
                  /* Selected Image Preview State */
                  <div className="upload-preview-card">
                    <div className="preview-image-box">
                      <img src={preview} alt="Skin lesion preview" className="preview-img-element" />
                    </div>

                    <div className="preview-file-bar">
                      <div className="preview-file-info">
                        <i className="far fa-image text-teal" aria-hidden="true"></i>
                        <div className="preview-file-text">
                          <strong className="preview-filename">{file?.name}</strong>
                          <span className="preview-filesize">
                            {(file?.size ? (file.size / (1024 * 1024)).toFixed(2) : 0)} MB
                          </span>
                        </div>
                      </div>

                      <div className="preview-btn-group">
                        <button
                          type="button"
                          className="btn btn-sm btn-outline"
                          onClick={() => inputRef.current?.click()}
                        >
                          <i className="fas fa-sync-alt" aria-hidden="true"></i>
                          <span>Change Image</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-outline text-danger"
                          onClick={clearFile}
                        >
                          <i className="fas fa-trash-alt" aria-hidden="true"></i>
                          <span>Remove</span>
                        </button>
                      </div>
                    </div>

                    <div style={{ marginTop: '10px', padding: '10px 12px', background: 'var(--bg-main, #f8fafc)', borderRadius: '8px', border: '1px solid var(--border)' }}>
                      <TimelineInput
                        idPrefix="primary-image-timeline"
                        label="Primary image timeline (optional)"
                        primary
                        value={primaryTimeline}
                        onChange={setPrimaryTimeline}
                      />
                    </div>

                    {/* Patient context — required for researcher/practitioner */}
                    {isPrivileged && (
                      <div className="upload-context-section patient-context-section">
                        <div className="patient-context-header">
                          <div className="patient-context-icon" aria-hidden="true">
                            <i className="fas fa-hospital-user"></i>
                          </div>
                          <div>
                            <label className="context-label" style={{ color: 'var(--primary)', marginBottom: '2px' }}>
                              Patient Information
                              {!isTestAccount && <span style={{ color: 'var(--danger, #e53e3e)', marginLeft: 4 }}>*</span>}
                            </label>
                            <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                              {isTestAccount
                                ? 'Optional — provide a patient ID to use and save that patient\'s history.'
                                : 'Required — uploads are linked to this patient\'s history for evolution tracking.'}
                            </div>
                          </div>
                        </div>

                        {patientError && (
                          <div className="upload-error-box" role="alert" style={{ marginTop: '8px' }}>
                            <i className="fas fa-circle-exclamation text-danger" aria-hidden="true"></i>
                            <span>{patientError}</span>
                          </div>
                        )}

                        <div className="patient-fields-row">
                          <div className="patient-field-group">
                            <label className="context-label" htmlFor="upload-patient-id">
                              Patient ID {!isTestAccount && <span style={{ color: 'var(--danger, #e53e3e)' }}>*</span>}
                            </label>
                            <input
                              id="upload-patient-id"
                              type="text"
                              list="patient-id-suggestions"
                              className="form-input-clean"
                              placeholder="e.g. P-10042 or MRN-8812"
                              value={patientId}
                              onChange={(e) => handlePatientIdChange(e.target.value)}
                              onBlur={handlePatientIdBlur}
                              aria-required={!isTestAccount}
                              autoComplete="off"
                            />
                            <datalist id="patient-id-suggestions">
                              {existingPatients.map((p) => (
                                <option key={p.patient_id} value={p.patient_id}>
                                  {p.patient_name}
                                </option>
                              ))}
                            </datalist>
                          </div>
                          <div className="patient-field-group">
                            <label className="context-label" htmlFor="upload-patient-name">
                              Patient Name {!isTestAccount && <span style={{ color: 'var(--danger, #e53e3e)' }}>*</span>}
                            </label>
                            <input
                              id="upload-patient-name"
                              type="text"
                              className="form-input-clean"
                              placeholder="Full name of the patient"
                              value={patientName}
                              onChange={(e) => {
                                setPatientName(e.target.value);
                                setPatientAutofilled(false);
                              }}
                              aria-required={!isTestAccount}
                            />
                          </div>
                        </div>

                        {patientAutofilled && (
                          <div className="patient-autofill-hint" style={{ marginTop: '8px', fontSize: '13px', color: '#10b981', display: 'flex', alignItems: 'center', gap: '6px' }}>
                            <i className="fas fa-check-circle" aria-hidden="true"></i>
                            <span>Patient record found: <strong>{patientName}</strong> (name automatically filled)</span>
                          </div>
                        )}

                        {existingPatients.length > 0 && (
                          <div style={{ marginTop: '10px' }}>
                            <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '5px' }}>
                              Recent patients (click to auto-fill):
                            </div>
                            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                              {existingPatients.slice(0, 5).map((p) => (
                                <button
                                  key={p.patient_id}
                                  type="button"
                                  className="patient-chip-btn"
                                  onClick={() => selectExistingPatient(p)}
                                  title={`Auto-fill ${p.patient_name} (${p.patient_id})`}
                                >
                                  <i className="fas fa-user-circle" aria-hidden="true"></i>
                                  <span>{p.patient_name} ({p.patient_id})</span>
                                </button>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Optional Location Context */}
                    <div className="upload-context-section">
                      <label className="context-label">Anatomical Location (Optional)</label>
                      <div className="location-pills-row">
                        {BODY_LOCATIONS.map((loc) => (
                          <button
                            key={loc}
                            type="button"
                            className={`location-pill ${lesionLocation === loc ? 'active' : ''}`}
                            onClick={() => setLesionLocation(loc)}
                          >
                            {loc}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Optional Observations Context */}
                    <div className="upload-context-section">
                      <label className="context-label" htmlFor="upload-notes">Observed Changes <span style={{color:'var(--text-muted)', fontWeight:400, fontSize:'12px'}}>(Optional — improves AI evidence matching)</span></label>
                      <textarea
                        id="upload-notes"
                        className="form-input-clean"
                        rows={3}
                        placeholder="e.g. Noticed darkening over past 2 months, occasional itching, slight size increase or shape change..."
                        value={notes}
                        onChange={(e) => setNotes(e.target.value)}
                        style={{ resize: 'vertical', minHeight: '80px' }}
                      />
                    </div>

                    {/* Optional Scale Reference Context */}
                    <div className="upload-context-section">
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
                        <label className="context-label" style={{ marginBottom: 0 }}>
                          Scale Reference (Optional)
                        </label>
                        <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                          {scaleMethod === 'none'
                            ? 'None (D returned in pixels; excluded from fusion score)'
                            : scaleMethod === 'auto'
                            ? 'Visible 1 mm scale marks are measured automatically; no entry needed'
                            : 'Physical calibration for lesion diameter'}
                        </span>
                      </div>

                      <div className="location-pills-row" style={{ marginBottom: '10px' }}>
                        {SCALE_OPTIONS.map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            className={`location-pill ${scaleMethod === opt.id ? 'active' : ''}`}
                            onClick={() => setScaleMethod(opt.id)}
                            title={opt.desc}
                          >
                            <i className={`fas ${opt.icon}`} style={{ marginRight: '6px' }}></i>
                            {opt.label}
                          </button>
                        ))}
                      </div>

                      {/* Line length input if Black Line selected */}
                      {scaleMethod === 'line' && (
                        <div style={{ marginTop: '8px', padding: '12px', background: 'var(--bg-card)', borderRadius: '8px', border: '1px solid var(--border)' }}>
                          <label className="context-label" htmlFor="upload-line-length" style={{ fontSize: '12px', marginBottom: '4px' }}>
                            Drawn Line Real Length (mm)
                          </label>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                            <input
                              id="upload-line-length"
                              type="number"
                              min="1"
                              max="100"
                              step="0.5"
                              className="form-input-clean"
                              placeholder="e.g. 10 (leave blank to return in pixels)"
                              value={lineLengthMm}
                              onChange={(e) => setLineLengthMm(e.target.value)}
                              style={{ maxWidth: '260px' }}
                            />
                            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>mm</span>
                          </div>
                          <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '4px' }}>
                            {lineLengthMm && parseFloat(lineLengthMm) > 0
                              ? `Scale calibrated to ${lineLengthMm} mm. Physical diameter will be calculated.`
                              : 'If left blank, diameter (D) is returned in pixels and excluded from fusion score.'}
                          </div>
                        </div>
                      )}

                      {/* Coin / Sticker selection dropdown if Circle selected */}
                      {scaleMethod === 'circle' && (
                        <div style={{ marginTop: '8px', padding: '12px', background: 'var(--bg-card)', borderRadius: '8px', border: '1px solid var(--border)' }}>
                          <label className="context-label" htmlFor="upload-coin-select" style={{ fontSize: '12px', marginBottom: '4px' }}>
                            Reference Object
                          </label>
                          <select
                            id="upload-coin-select"
                            className="form-input-clean"
                            value={coinKey}
                            onChange={(e) => setCoinKey(e.target.value)}
                            style={{ maxWidth: '320px' }}
                          >
                            {COIN_REFERENCES.map((c) => (
                              <option key={c.key} value={c.key}>{c.label}</option>
                            ))}
                          </select>
                        </div>
                      )}
                    </div>

                    {/* Historical Images for Evolution */}
                    <div className="upload-context-section" style={{ background: 'var(--bg-card)', padding: '16px', borderRadius: '12px', border: '1px dashed var(--primary)', marginTop: '24px' }}>

                      {/* Doctor-Entered Diameter — shown only to privileged users */}
                      {isPrivileged && (
                        <div className="upload-context-section" style={{ background: 'var(--bg-card)', padding: '14px', borderRadius: '10px', border: '1px solid var(--border)', marginBottom: '16px' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '10px' }}>
                            <div style={{ background: 'var(--primary-bg)', color: 'var(--primary)', width: '30px', height: '30px', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                              <i className="fas fa-ruler-horizontal" aria-hidden="true"></i>
                            </div>
                            <div>
                              <label className="context-label" htmlFor="upload-doctor-diameter" style={{ marginBottom: '2px', color: 'var(--primary)', fontSize: '14px' }}>
                                Clinician-Measured Diameter (D)
                              </label>
                              <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                                Optional — enter the physically measured diameter if you have a calliper or ruler reading. Overrides auto-calibrated measurement.
                              </div>
                            </div>
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                            <input
                              id="upload-doctor-diameter"
                              type="number"
                              min="0.1"
                              max="150"
                              step="0.1"
                              className="form-input-clean"
                              placeholder="e.g. 7.5"
                              value={doctorDiameterMm}
                              onChange={(e) => setDoctorDiameterMm(e.target.value)}
                              style={{ maxWidth: '180px' }}
                              aria-describedby="doctor-diameter-hint"
                            />
                            <span style={{ fontSize: '13px', color: 'var(--text-muted)', fontWeight: 500 }}>mm</span>
                            {doctorDiameterMm && parseFloat(doctorDiameterMm) > 0 && (
                              <span
                                id="doctor-diameter-hint"
                                style={{
                                  fontSize: '12px',
                                  padding: '3px 10px',
                                  borderRadius: '10px',
                                  fontWeight: 600,
                                  background: parseFloat(doctorDiameterMm) > 6 ? 'rgba(239,68,68,0.10)' : 'rgba(34,197,94,0.10)',
                                  color: parseFloat(doctorDiameterMm) > 6 ? 'var(--danger,#ef4444)' : 'var(--accent-green)',
                                  border: `1px solid ${parseFloat(doctorDiameterMm) > 6 ? 'rgba(239,68,68,0.3)' : 'rgba(34,197,94,0.3)'}`,
                                }}
                              >
                                {parseFloat(doctorDiameterMm) > 6 ? '⚠ Exceeds 6 mm threshold' : '✓ Within 6 mm threshold'}
                              </span>
                            )}
                          </div>
                          {doctorDiameterMm && parseFloat(doctorDiameterMm) > 0 && (
                            <div style={{ marginTop: '6px', fontSize: '11px', color: 'var(--text-muted)' }}>
                              <i className="fas fa-info-circle" style={{ marginRight: 4 }}></i>
                              This value will be used as the authoritative diameter (D) for the ABCDE assessment and fusion score.
                            </div>
                          )}
                        </div>
                      )}
                      <div style={{ display: 'flex', alignItems: 'center', marginBottom: '12px' }}>
                        <div style={{ background: 'var(--primary-bg)', color: 'var(--primary)', width: '32px', height: '32px', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', marginRight: '12px' }}>
                          <i className="fas fa-clock-rotate-left"></i>
                        </div>
                        <div>
                          <label className="context-label" style={{ marginBottom: '2px', color: 'var(--primary)', fontSize: '15px' }}>Longitudinal Tracking (Evolution)</label>
                          <div style={{ color: 'var(--text-muted)', fontSize: '13px' }}>
                            {patientId.trim()
                                ? `All available history for patient ${patientId.trim()} is included automatically. New patients start with no stored history.`
                                : 'Enter a patient ID to use that patient\'s complete available history. New patients start with no stored history.'}
                          </div>
                        </div>
                      </div>

                      {/* Patient Historical Visits Preview */}
                      {patientId.trim() && (
                        <div className="patient-history-preview" style={{ marginBottom: '16px', background: 'var(--bg-main, #f8fafc)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border)' }}>
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
                            <span style={{ fontSize: '13px', fontWeight: '600', color: 'var(--text-main)' }}>
                              <i className="fas fa-history" style={{ marginRight: '6px', color: 'var(--primary)' }}></i>
                              Prior Visits for Patient {patientId.trim()} {patientName ? `(${patientName})` : ''}
                            </span>
                            {loadingPatientHistory && (
                              <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                                <i className="fas fa-spinner fa-spin" style={{ marginRight: '4px' }}></i> Checking history…
                              </span>
                            )}
                          </div>

                          {!loadingPatientHistory && patientHistoryVisits.length === 0 && (
                            <div style={{ fontSize: '12px', color: 'var(--text-muted)', fontStyle: 'italic', padding: '6px 0' }}>
                              <i className="fas fa-info-circle" style={{ marginRight: '5px' }}></i>
                              No previous visits recorded for Patient <strong>{patientId.trim()}</strong> under your account. This scan will establish the baseline visit.
                            </div>
                          )}

                          {!loadingPatientHistory && patientHistoryVisits.length > 0 && (
                            <div>
                              <div style={{ fontSize: '12px', color: 'var(--primary)', marginBottom: '8px', fontWeight: '500' }}>
                                <i className="fas fa-check-circle" style={{ marginRight: '4px' }}></i>
                                {patientHistoryVisits.length} prior {patientHistoryVisits.length === 1 ? 'visit' : 'visits'} automatically included for parameter E calculation:
                              </div>
                              <div style={{ display: 'flex', gap: '10px', overflowX: 'auto', paddingBottom: '8px' }}>
                                {patientHistoryVisits.map((item, idx) => {
                                  const dateStr = item.timestamp ? new Date(item.timestamp).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' }) : 'Previous';
                                  const isMalignant = String(item.prediction).toLowerCase().includes('melanoma') && !String(item.prediction).toLowerCase().includes('non');
                                  return (
                                    <div
                                      key={item.analysis_id || idx}
                                      style={{
                                        flex: '0 0 auto',
                                        width: '84px',
                                        textAlign: 'center',
                                        background: 'var(--bg-card, #ffffff)',
                                        borderRadius: '8px',
                                        padding: '6px',
                                        border: '1px solid var(--border)',
                                        boxShadow: '0 1px 3px rgba(0,0,0,0.06)'
                                      }}
                                    >
                                      <div
                                        style={{
                                          width: '72px',
                                          height: '72px',
                                          borderRadius: '6px',
                                          margin: '0 auto 4px auto',
                                          background: `#f1f5f9 url(/static/uploads/${item.analysis_id}.png) center/cover no-repeat`,
                                          border: '1px solid var(--border)',
                                        }}
                                        title={`Visit ${idx + 1}: ${item.prediction || 'Completed'} (${dateStr})`}
                                      />
                                      <div style={{ fontSize: '10px', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                                        {dateStr}
                                      </div>
                                      <div
                                        style={{
                                          fontSize: '10px',
                                          fontWeight: '600',
                                          color: isMalignant ? 'var(--danger, #ef4444)' : 'var(--success, #10b981)',
                                          whiteSpace: 'nowrap',
                                          overflow: 'hidden',
                                          textOverflow: 'ellipsis'
                                        }}
                                      >
                                        {item.prediction || 'Complete'}
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      <label htmlFor="upload-additional-files" className="context-label" style={{ fontSize: '13px' }}>Upload additional images if available (optional, multiple files)</label>
                      <p style={{ color: 'var(--text-muted)', fontSize: '13px', marginBottom: '8px' }}>Choose earlier images of this patient's lesion. JPG, JPEG, PNG or WEBP, up to {MAX_MB} MB per file.</p>
                      <input
                        id="upload-additional-files"
                        ref={historicalInputRef}
                        type="file"
                        multiple
                        accept=".jpeg,.jpg,.png,.webp,image/jpeg,image/png,image/webp"
                        onChange={(e) => {
                          const candidates = Array.from(e.target.files || []);
                          const invalidFile = candidates.find(candidate => validateFile(candidate));
                          if (invalidFile) {
                            setError(`${invalidFile.name}: ${validateFile(invalidFile)}`);
                            e.target.value = '';
                            return;
                          }
                          const newItems = candidates.map((hf, idx) => ({
                            id: `${Date.now()}-${idx}-${hf.name}`,
                            file: hf,
                            preview: URL.createObjectURL(hf),
                            timeline: { mode: '', date: '', amount: '' },
                          }));
                          setHistoricalFiles((prev) => [...prev, ...newItems]);
                          e.target.value = '';
                          setError(null);
                        }}
                        style={{ display: 'block', fontSize: '14px', width: '100%', padding: '8px', background: 'var(--bg-main)', borderRadius: '6px', border: '1px solid var(--border)' }}
                      />
                      {historicalFiles.length > 0 && (
                        <div style={{ marginTop: '12px' }}>
                          <div style={{ fontSize: '13px', color: 'var(--primary)', fontWeight: '500', display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '8px' }}>
                            <i className="fas fa-check-circle"></i>
                            {historicalFiles.length} additional image(s) selected — enter each timeline or explicitly skip it:
                          </div>
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                            {historicalFiles.map((item, idx) => (
                              <div
                                key={item.id}
                                style={{
                                  display: 'flex',
                                  flexDirection: 'column',
                                  gap: '8px',
                                  padding: '10px',
                                  background: 'var(--bg-main, #f8fafc)',
                                  borderRadius: '8px',
                                  border: '1px solid var(--border)',
                                }}
                              >
                                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '10px' }}>
                                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px', minWidth: 0 }}>
                                    <img
                                      src={item.preview}
                                      alt={item.file.name}
                                      style={{ width: '40px', height: '40px', objectFit: 'cover', borderRadius: '6px', border: '1px solid var(--border)', flexShrink: 0 }}
                                    />
                                    <div style={{ minWidth: 0 }}>
                                      <div style={{ fontSize: '13px', fontWeight: 600, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                                        {item.file.name}
                                      </div>
                                      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                                        {(item.file.size / (1024 * 1024)).toFixed(2)} MB
                                      </div>
                                    </div>
                                  </div>
                                  <button
                                    type="button"
                                    className="btn btn-sm btn-outline text-danger"
                                    onClick={() => {
                                      setHistoricalFiles((prev) => {
                                        const target = prev[idx];
                                        if (target?.preview) URL.revokeObjectURL(target.preview);
                                        return prev.filter((_, i) => i !== idx);
                                      });
                                    }}
                                  >
                                    Remove
                                  </button>
                                </div>
                                <TimelineInput
                                  idPrefix={`hist-timeline-${idx}`}
                                  label={`Image ${idx + 2} timeline`}
                                  value={item.timeline}
                                  onChange={(nextTl) => {
                                    setHistoricalFiles((prev) =>
                                      prev.map((entry, i) => (i === idx ? { ...entry, timeline: nextTl } : entry))
                                    );
                                  }}
                                />
                              </div>
                            ))}
                          </div>
                          <p className="timeline-help">Skipped dates stay unknown. These images are saved with this upload and compared visually for E; their order in time is not assumed.</p>
                        </div>
                      )}
                    </div>

                    {/* Analyze Action */}
                    <div className="upload-cta-row">
                      <button
                        type="button"
                        className="btn btn-primary btn-analyze-full"
                        onClick={startAnalysis}
                        disabled={!file}
                      >
                        <i className="fas fa-microscope" aria-hidden="true"></i>
                        <span>Analyze Image</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Error Message */}
                {error && (
                  <div className="upload-error-box" role="alert">
                    <i className="fas fa-circle-exclamation text-danger" aria-hidden="true"></i>
                    <span>{error}</span>
                  </div>
                )}
              </div>
            )}

            {/* Analysis Loading State */}
            {workflowState === 'analyzing' && (
              <div className="card analysis-loading-card" aria-live="polite">
                <div className="loading-header">
                  <h2 className="loading-title">Analyzing your image</h2>
                  <p className="loading-subtitle">
                    Please wait while MelaDetect AI processes the lesion image.
                  </p>
                </div>

                {preview && (
                  <div className="loading-preview-mini">
                    <img src={preview} alt="Lesion being analyzed" />
                  </div>
                )}

                {/* Subtle Progress Track */}
                <div className="progress-track-clean">
                  <div
                    className="progress-fill-clean"
                    style={{ width: `${((currentStepIndex + 1) / ANALYSIS_STEPS.length) * 100}%` }}
                  ></div>
                </div>

                {/* Step Checklist */}
                <div className="analysis-steps-list">
                  {ANALYSIS_STEPS.map((s, index) => {
                    const isDone = index < currentStepIndex;
                    const isCurrent = index === currentStepIndex;

                    return (
                      <div
                        key={s.id}
                        className={`analysis-step-item ${isDone ? 'step-done' : isCurrent ? 'step-current' : 'step-pending'}`}
                      >
                        <span className="step-indicator" aria-hidden="true">
                          {isDone ? (
                            <i className="fas fa-check"></i>
                          ) : isCurrent ? (
                            <span className="step-pulse-dot"></span>
                          ) : (
                            <span className="step-circle-dot"></span>
                          )}
                        </span>
                        <span className="step-label-text">{s.label}</span>
                      </div>
                    );
                  })}
                </div>

                <p className="loading-calm-note">
                  AI algorithms are evaluating lesion contours, pigment distribution, and clinical criteria.
                </p>
              </div>
            )}

            {/* Analysis Complete State */}
            {workflowState === 'complete' && completedAnalysis && (
              <div className="card analysis-complete-card" aria-live="polite">
                <div className="complete-badge-row">
                  <div className="complete-icon-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <div>
                    <h2 className="complete-title">Analysis Complete</h2>
                    <p className="complete-subtitle">Your skin lesion assessment is ready.</p>
                  </div>
                </div>

                {/* Clean Result Summary */}
                <div className="complete-summary-box">
                  <div className="summary-item">
                    <span className="summary-item-label">Risk Assessment</span>
                    <div className="summary-item-value">
                      <span className={`risk-badge ${riskDetails?.class}`}>
                        {riskDetails?.label}
                      </span>
                    </div>
                  </div>

                  <div className="summary-item">
                    <span className="summary-item-label">Confidence</span>
                    <div className="summary-item-value">
                      <strong className="summary-confidence-number">
                        {riskDetails?.confidence}%
                      </strong>
                    </div>
                  </div>

                  <div className="summary-item">
                    <span className="summary-item-label">Assessment Generated</span>
                    <div className="summary-item-value text-secondary">
                      {new Date().toLocaleDateString('en-US', {
                        month: 'long',
                        day: 'numeric',
                        year: 'numeric',
                      })}
                    </div>
                  </div>
                </div>

                {/* Action Buttons */}
                <div className="complete-actions-bar">
                  <button
                    type="button"
                    className="btn btn-primary btn-lg complete-action-btn"
                    onClick={handleViewReport}
                  >
                    <i className="fas fa-file-waveform" aria-hidden="true"></i>
                    <span>View Report</span>
                  </button>

                  <button
                    type="button"
                    className="btn btn-secondary btn-lg complete-action-btn"
                    onClick={handleDownloadReport}
                  >
                    <i className="fas fa-download" aria-hidden="true"></i>
                    <span>Download Report</span>
                  </button>
                </div>

                <button
                  type="button"
                  className="complete-restart-btn"
                  onClick={clearFile}
                >
                  Start another skin check
                </button>
              </div>
            )}
          </div>

          {/* RIGHT COLUMN: Quick tips recap */}
          <div className="skin-check-side-col">
            <div className="card upload-instructions-card">
              <div className="instructions-header">
                <h3 className="instructions-title">Quick Reminders</h3>
                <p className="instructions-subtitle">Tips for a clearer analysis</p>
              </div>

              <ul className="instructions-checklist" aria-label="Image capture guidelines">
                <li className="instruction-item">
                  <div className="instruction-check-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <span>Use a clear, well-focused image</span>
                </li>
                <li className="instruction-item">
                  <div className="instruction-check-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <span>Use good, even lighting</span>
                </li>
                <li className="instruction-item">
                  <div className="instruction-check-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <span>Keep the lesion fully visible</span>
                </li>
                <li className="instruction-item">
                  <div className="instruction-check-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <span>Avoid heavy shadows or reflections</span>
                </li>
                <li className="instruction-item">
                  <div className="instruction-check-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <span>Do not use filters or edited images</span>
                </li>
                <li className="instruction-item">
                  <div className="instruction-check-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <span>Keep the camera parallel to the skin</span>
                </li>
                <li className="instruction-item">
                  <div className="instruction-check-circle" aria-hidden="true">
                    <i className="fas fa-check"></i>
                  </div>
                  <span>Include only one main lesion when possible</span>
                </li>
              </ul>

              <div className="instructions-specs-box">
                <div className="specs-title">Image requirements</div>
                <div className="specs-detail">
                  <span>Formats: JPG, JPEG, PNG, WEBP</span>
                  <span>Maximum size: {MAX_MB} MB</span>
                </div>
              </div>

              <button
                type="button"
                className="btn btn-ghost btn-sm instructions-back-btn"
                onClick={() => { setInstructionsAcknowledged(false); clearFile(); }}
              >
                <i className="fas fa-arrow-left" aria-hidden="true"></i>
                <span>Back to Instructions</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Subtle Medical Disclaimer */}
      <footer className="medical-disclaimer-box" role="note">
        <p>
          MelaDetect AI provides AI-assisted information and is not a medical diagnosis. If you notice concerning or changing skin lesions, consider consulting a qualified healthcare professional.
        </p>
      </footer>
    </div>
  );
}
