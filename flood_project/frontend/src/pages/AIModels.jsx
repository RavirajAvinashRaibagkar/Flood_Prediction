import { useState, useRef } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts'
import { predictImage, predictTimeseries } from '../services/api'
import { Link } from 'react-router-dom'
import modelMetrics from '../data/model_metrics.json'

const tabs = [
    { id: 'gbm', label: 'River Gauge Model', icon: '📊' },
    { id: 'classifier', label: 'CNN Flood Classifier', icon: '🛰️' },
    { id: 'risk', label: 'Composite Risk Score', icon: '🛡️' },
    { id: 'benchmarks', label: 'Honest Model Benchmarks', icon: '📈' },
]

export default function AIModels() {
    const [activeTab, setActiveTab] = useState('gbm')
    const [classifierResult, setClassifierResult] = useState(null)
    const [gbmForecastData, setGbmForecastData] = useState([])
    const [gbmMetadata, setGbmMetadata] = useState(null)
    const [forecastError, setForecastError] = useState('')
    const [uploading, setUploading] = useState(false)
    const [uploadError, setUploadError] = useState('')
    const [previewUrl, setPreviewUrl] = useState(null)
    const fileInputRef = useRef(null)
    const csvInputRef = useRef(null)

    const handleTimeseriesUpload = async (event) => {
        const file = event.target.files?.[0]
        if (!file) return
        setUploading(true)
        setForecastError('')
        try {
            const body = new FormData()
            body.append('file', file)
            const { data } = await predictTimeseries(body)
            setGbmMetadata({
                predictedLevel: data.predicted_level_m ?? data.predictions?.[0]?.predicted_level,
                dangerLevel: data.danger_level_m,
                pExceed: data.p_exceed_danger ?? data.predictions?.[0]?.p_exceed_danger,
                confidenceInterval: data.confidence_interval_80,
                model: data.model,
                presentation: data.presentation || "danger-level baseline + calibrated uncertainty",
            })
            setGbmForecastData((data.predictions || []).map(point => ({
                hour: `+${point.hour}h`,
                predicted: point.predicted_level,
                upper: point.upper_ci,
                lower: point.lower_ci,
            })))
        } catch (error) {
            setGbmForecastData([])
            setGbmMetadata(null)
            setForecastError(error.response?.data?.detail || error.message || 'Gauge forecast failed.')
        } finally {
            setUploading(false)
            event.target.value = ''
        }
    }

    const handleImageUpload = async (e) => {
        const file = e.target.files?.[0]
        if (!file) return

        setPreviewUrl(URL.createObjectURL(file))
        setUploading(true)
        setUploadError('')
        try {
            const body = new FormData()
            body.append('file', file)
            const { data } = await predictImage(body)
            setClassifierResult(data)
        } catch (error) {
            setUploadError(error.response?.data?.detail || error.message || 'Image analysis failed.')
            setClassifierResult(null)
        } finally {
            setUploading(false)
            e.target.value = ''
        }
    }

    const { gbm_gauge, cnn_classifier, learned_risk_score } = modelMetrics.active_models

    return (
        <div className="p-4 sm:p-6 lg:p-8 space-y-6">
            {/* Header */}
            <div>
                <h1 className="text-2xl font-bold gradient-text">AI Model Visualization & Audit</h1>
                <p className="text-sm text-slate-500 mt-1">
                    Audited, leak-free machine learning stack with honest baselines and calibrated uncertainty
                </p>
            </div>
            <Link to="/" className="inline-flex rounded-lg border border-white/10 px-3 py-2 text-sm text-slate-300 hover:border-cyan-500/40">← Back to Dashboard</Link>

            {/* Tabs */}
            <div className="flex flex-wrap gap-2 p-1 bg-white/5 rounded-xl w-full sm:w-fit">
                {tabs.map(tab => (
                    <button
                        key={tab.id}
                        onClick={() => setActiveTab(tab.id)}
                        className={`flex items-center gap-2 px-3 sm:px-5 py-2.5 rounded-lg text-xs sm:text-sm font-medium transition-all duration-200 ${
                            activeTab === tab.id
                                ? 'bg-gradient-to-r from-blue-600/30 to-cyan-500/20 text-blue-400 border border-blue-500/20 shadow-lg'
                                : 'text-slate-400 hover:text-slate-300 hover:bg-white/5'
                        }`}
                    >
                        <span>{tab.icon}</span>
                        {tab.label}
                        {tab.id === 'risk' && (
                            <span className="ml-1.5 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
                                {learned_risk_score.badge}
                            </span>
                        )}
                    </button>
                ))}
            </div>

            {/* Tab Content */}
            <div className="glass-card p-6">
                {activeTab === 'gbm' && (
                    <div className="space-y-6">
                        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
                            <div className="flex items-center gap-4">
                                <div className="w-12 h-12 rounded-xl bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center text-xl">📊</div>
                                <div>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <h2 className="text-lg font-bold text-slate-200">River Gauge Level & Danger Risk (v4)</h2>
                                        <span className="px-2 py-0.5 text-xs rounded bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
                                            {gbm_gauge.presentation}
                                        </span>
                                    </div>
                                    <p className="text-xs text-slate-400 mt-0.5">
                                        XGBoost residual estimator + Gauge-Grouped Split-Conformal 80% intervals (±{gbm_gauge.conformal_prediction_intervals.q_conf_80_m} m, width {gbm_gauge.conformal_prediction_intervals.mean_interval_width_m} m) + Isotonic Exceedance Classifier
                                    </p>
                                </div>
                            </div>
                            <button
                                type="button"
                                onClick={() => csvInputRef.current?.click()}
                                className="rounded-lg border border-cyan-500/30 px-4 py-2 text-sm text-cyan-300 hover:bg-cyan-500/10 transition-colors"
                            >
                                Upload Gauge CSV
                            </button>
                            <input ref={csvInputRef} type="file" accept=".csv,text/csv" className="hidden" onChange={handleTimeseriesUpload} />
                        </div>

                        {/* Honest Finding Alert */}
                        <div className="p-4 rounded-xl border border-cyan-500/20 bg-cyan-500/5 text-xs text-slate-300 space-y-1.5">
                            <div className="font-semibold text-cyan-300 flex items-center gap-2">
                                <span>ℹ️</span> Audited Baseline Reality (Unseen River Gauges)
                            </div>
                            <p className="text-slate-400">
                                On unseen gauges, tuned XGBoost (Test MAE: <strong>{gbm_gauge.metrics.test.mae} m</strong>) does <strong>not</strong> beat the primary baseline of predicting station danger level (Predict 0 Test MAE: <strong>{gbm_gauge.baselines.predict_zero.test_mae} m</strong>). The paired bootstrap difference is <strong>{gbm_gauge.paired_bootstrap_test_vs_predict0.xgboost_difference_mae_m} m</strong> [95% CI: {gbm_gauge.paired_bootstrap_test_vs_predict0.xgboost_ci_95[0]} to {gbm_gauge.paired_bootstrap_test_vs_predict0.xgboost_ci_95[1]} m], which contains zero.
                            </p>
                            <p className="text-slate-400">
                                Real model skill is in <strong>danger exceedance classification</strong>: PR-AUC <strong>{gbm_gauge.danger_exceedance_classifier.model_pr_auc}</strong> vs no-skill base rate <strong>{gbm_gauge.danger_exceedance_classifier.base_rate_test_no_skill_line}</strong> (+{gbm_gauge.danger_exceedance_classifier.skill_above_base_rate} skill), with <strong>{(gbm_gauge.danger_exceedance_classifier.precision_at_top_20pct_risk * 100).toFixed(1)}% precision</strong> in the top 20% highest risk alerts.
                            </p>
                        </div>

                        {uploading && (
                            <div className="flex items-center gap-3 p-4 rounded-xl border border-cyan-500/20 bg-cyan-500/5 text-sm text-cyan-300">
                                <div className="w-5 h-5 border-2 border-cyan-500/30 border-t-cyan-400 rounded-full animate-spin"></div>
                                <span>Running leak-free XGBoost + ±{gbm_gauge.conformal_prediction_intervals.q_conf_80_m} m conformal inference...</span>
                            </div>
                        )}

                        {forecastError && (
                            <div className="p-4 rounded-xl border border-rose-500/30 bg-rose-500/10 text-sm text-rose-300 flex items-center justify-between" role="alert">
                                <span>{forecastError}</span>
                                <button type="button" onClick={() => setForecastError('')} className="text-xs underline ml-4">Dismiss</button>
                            </div>
                        )}

                        {!uploading && !forecastError && gbmForecastData.length === 0 && (
                            <div className="p-4 rounded-xl border border-dashed border-white/15 bg-white/[0.02] text-center text-xs text-slate-400">
                                No gauge CSV uploaded yet. Upload a 36-feature INDOFLOODS-compatible CSV to inspect live predictions, ±{gbm_gauge.conformal_prediction_intervals.q_conf_80_m} m intervals, and P(exceed danger).
                            </div>
                        )}

                        {gbmMetadata && (
                            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-4">
                                <ResultCard label="Predicted Peak" value={`${gbmMetadata.predictedLevel} m`} color="#06b6d4" />
                                <ResultCard label="Danger Level" value={`${gbmMetadata.dangerLevel} m`} color="#f59e0b" />
                                <ResultCard label="P(Exceed Danger)" value={`${(gbmMetadata.pExceed * 100).toFixed(1)}%`} color={gbmMetadata.pExceed > 0.5 ? '#ef4444' : '#22c55e'} />
                                <ResultCard label="Conformal 80% Interval" value={`${gbmMetadata.confidenceInterval?.[0]} - ${gbmMetadata.confidenceInterval?.[1]} m`} color="#8b5cf6" />
                            </div>
                        )}

                        <div className="h-72">
                            <ResponsiveContainer width="100%" height="100%">
                                <AreaChart data={gbmForecastData.length > 0 ? gbmForecastData : [
                                    { hour: '+1h', predicted: 24.5, upper: 26.38, lower: 22.62 },
                                    { hour: '+6h', predicted: 25.1, upper: 26.98, lower: 23.22 },
                                    { hour: '+12h', predicted: 25.8, upper: 27.68, lower: 23.92 },
                                    { hour: '+24h', predicted: 25.2, upper: 27.08, lower: 23.32 },
                                ]} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                                    <defs>
                                        <linearGradient id="gbmGradient" x1="0" y1="0" x2="0" y2="1">
                                            <stop offset="0%" stopColor="#06b6d4" stopOpacity={0.25} />
                                            <stop offset="100%" stopColor="#06b6d4" stopOpacity={0} />
                                        </linearGradient>
                                        <linearGradient id="gbmCiGradient" x1="0" y1="0" x2="0" y2="1">
                                            <stop offset="0%" stopColor="#8b5cf6" stopOpacity={0.15} />
                                            <stop offset="100%" stopColor="#8b5cf6" stopOpacity={0} />
                                        </linearGradient>
                                    </defs>
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                                    <XAxis dataKey="hour" tick={{ fill: '#64748b', fontSize: 10 }} tickLine={false} axisLine={{ stroke: 'rgba(255,255,255,0.06)' }} />
                                    <YAxis tick={{ fill: '#64748b', fontSize: 10 }} tickLine={false} axisLine={{ stroke: 'rgba(255,255,255,0.06)' }} />
                                    <Tooltip contentStyle={{ background: 'rgba(15,23,42,0.95)', border: '1px solid rgba(6,182,212,0.2)', borderRadius: '12px', fontSize: '12px', color: '#e2e8f0' }} />
                                    <Area type="monotone" dataKey="upper" stroke="none" fill="url(#gbmCiGradient)" />
                                    <Area type="monotone" dataKey="lower" stroke="none" fill="#0a0e1a" />
                                    <Area type="monotone" dataKey="predicted" stroke="#06b6d4" fill="url(#gbmGradient)" strokeWidth={2.5} dot={false} />
                                </AreaChart>
                            </ResponsiveContainer>
                        </div>
                    </div>
                )}

                {activeTab === 'classifier' && (
                    <div className="space-y-6">
                        <div className="flex items-center gap-4 mb-4">
                            <div className="w-12 h-12 rounded-xl bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-xl">🛰️</div>
                            <div>
                                <h2 className="text-lg font-bold text-slate-200">CNN Flood Classifier (Calibrated)</h2>
                                <p className="text-xs text-slate-500">Fine-tuned MobileNetV2 with temperature scaling on Sen1Floods11 HandLabeled data</p>
                            </div>
                        </div>

                        {/* Satellite Model Details Card */}
                        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                            <div className="glass-card p-4 rounded-xl border border-white/5">
                                <div className="text-xs text-slate-400 uppercase font-medium">Test PR-AUC (Chip 95% CI)</div>
                                <div className="text-xl font-bold font-mono text-cyan-400 mt-1">{cnn_classifier.metrics.test.pr_auc.toFixed(3)}</div>
                                <div className="text-[11px] text-slate-500 mt-0.5">
                                    [{cnn_classifier.chip_bootstrap_ci_95.test.pr_auc_ci_95[0]} - {cnn_classifier.chip_bootstrap_ci_95.test.pr_auc_ci_95[1]}] (88 chips)
                                </div>
                            </div>
                            <div className="glass-card p-4 rounded-xl border border-white/5">
                                <div className="text-xs text-slate-400 uppercase font-medium">Bolivia Holdout (15 Chips)</div>
                                <div className="text-xl font-bold font-mono text-purple-400 mt-1">{cnn_classifier.metrics.bolivia_holdout.pr_auc.toFixed(3)}</div>
                                <div className="text-[11px] text-slate-500 mt-0.5">
                                    [{cnn_classifier.chip_bootstrap_ci_95.bolivia.pr_auc_ci_95[0]} - {cnn_classifier.chip_bootstrap_ci_95.bolivia.pr_auc_ci_95[1]}] (132 patches)
                                </div>
                            </div>
                            <div className="glass-card p-4 rounded-xl border border-white/5">
                                <div className="text-xs text-slate-400 uppercase font-medium">11-Event Generalization Spread</div>
                                <div className="text-xl font-bold font-mono text-emerald-400 mt-1">
                                    {cnn_classifier.event_spread_summary.pr_auc_spread.min.toFixed(2)} - {cnn_classifier.event_spread_summary.pr_auc_spread.max.toFixed(2)}
                                </div>
                                <div className="text-[11px] text-slate-500 mt-0.5">
                                    Median PR-AUC: {cnn_classifier.event_spread_summary.pr_auc_spread.median.toFixed(3)} across 11 flood events
                                </div>
                            </div>
                        </div>

                        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                            <div className="border-2 border-dashed border-white/10 rounded-xl p-8 text-center hover:border-blue-500/30 transition-colors cursor-pointer"
                                onClick={() => fileInputRef.current?.click()}>
                                <input ref={fileInputRef} type="file" accept="image/*" className="hidden" onChange={handleImageUpload} />
                                {previewUrl ? (
                                    <img src={previewUrl} alt="Preview" className="max-h-64 mx-auto rounded-lg" />
                                ) : (
                                    <>
                                        <div className="text-4xl mb-3">🛰️</div>
                                        <p className="text-sm text-slate-400">Click to upload satellite image</p>
                                        <p className="text-xs text-slate-600 mt-1">PNG, JPG, TIF — 128×128 or 224×224</p>
                                    </>
                                )}
                            </div>

                            <div className="space-y-4">
                                {uploading ? (
                                    <div className="flex flex-col items-center justify-center h-full gap-4">
                                        <div className="w-12 h-12 border-4 border-blue-500/20 border-t-blue-500 rounded-full animate-spin"></div>
                                        <p className="text-sm text-slate-400">Running calibrated CNN inference...</p>
                                    </div>
                                ) : classifierResult ? (
                                    <>
                                        <ResultCard label="Flood Probability (Calibrated)"
                                            value={`${(classifierResult.flood_probability * 100).toFixed(1)}%`}
                                            color={classifierResult.flood_detected ? '#ef4444' : '#22c55e'} />
                                        <ResultCard label="Flood Classification"
                                            value={classifierResult.flood_detected ? 'FLOOD DETECTED' : 'NO FLOOD DETECTED'}
                                            color={classifierResult.flood_detected ? '#ef4444' : '#22c55e'} />
                                        <ResultCard label="Model Confidence"
                                            value={`${(classifierResult.confidence * 100).toFixed(1)}%`}
                                            color="#3b82f6" />
                                        <ResultCard label="Water Pixel Fraction"
                                            value={`${(classifierResult.water_area_fraction * 100).toFixed(1)}%`}
                                            color="#8b5cf6" />
                                        <div className="text-[11px] text-slate-500 mt-2">
                                            Model: {classifierResult.model} | Temp: {classifierResult.temperature || cnn_classifier.temperature} | Threshold: {classifierResult.optimal_threshold || cnn_classifier.optimal_threshold}
                                        </div>
                                    </>
                                ) : (
                                    <div className="flex items-center justify-center h-full text-slate-600 text-sm">
                                        Upload an image to evaluate flood presence
                                    </div>
                                )}
                                {uploadError && <p className="text-sm text-rose-400" role="alert">{uploadError}</p>}
                            </div>
                        </div>
                    </div>
                )}

                {activeTab === 'risk' && (
                    <div className="space-y-6">
                        <div className="flex items-center justify-between">
                            <div className="flex items-center gap-4">
                                <div className="w-12 h-12 rounded-xl bg-amber-500/10 border border-amber-500/20 flex items-center justify-center text-xl">🛡️</div>
                                <div>
                                    <div className="flex items-center gap-2">
                                        <h2 className="text-lg font-bold text-slate-200">{learned_risk_score.name}</h2>
                                        <span className="px-2 py-0.5 text-xs font-bold rounded bg-amber-500/20 text-amber-300 border border-amber-500/30 uppercase tracking-wider">
                                            {learned_risk_score.badge}
                                        </span>
                                    </div>
                                    <p className="text-xs text-slate-400 mt-0.5">{learned_risk_score.status}</p>
                                </div>
                            </div>
                        </div>

                        {/* Unvalidated Banner */}
                        <div className="p-4 rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-200 text-sm space-y-2">
                            <div className="font-bold flex items-center gap-2 text-amber-400">
                                <span>⚠️</span> Demo-Calibrated Model — Not Validated Against Real Events
                            </div>
                            <p className="text-xs text-slate-300 leading-relaxed">
                                {learned_risk_score.limitation_note}
                            </p>
                            <p className="text-xs text-slate-400">
                                Circular evaluation metrics (such as Brier 0.0099 or AUC 0.9987 evaluated on synthetic labels) have been completely removed from this project. Real validation requires continuous, non-event hydrological time series data.
                            </p>
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            <div className="glass-card p-5 rounded-xl border border-white/5 space-y-3">
                                <h3 className="text-sm font-semibold text-slate-200">Input Features (Live Backend Fetchable)</h3>
                                <ul className="list-disc list-inside text-xs text-slate-400 space-y-1">
                                    <li><code>rainfall_norm</code>: Cumulative precipitation normalized by historical seasonal range</li>
                                    <li><code>river_norm</code>: Gauge level relative to station warning and danger thresholds</li>
                                    <li><code>elevation_factor</code>: Catchment slope and elevation vulnerability</li>
                                    <li><code>cnn_prob</code>: Satellite flood detection confidence (where imagery is available)</li>
                                </ul>
                            </div>
                            <div className="glass-card p-5 rounded-xl border border-white/5 space-y-3">
                                <h3 className="text-sm font-semibold text-slate-200">Operational Risk Level Tiers</h3>
                                <div className="space-y-2 text-xs">
                                    <div className="flex justify-between p-2 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-300">
                                        <span>LOW (0.00 - 0.35)</span>
                                        <span>Normal monitoring</span>
                                    </div>
                                    <div className="flex justify-between p-2 rounded bg-yellow-500/10 border border-yellow-500/20 text-yellow-300">
                                        <span>MODERATE (0.35 - 0.60)</span>
                                        <span>Advisory issued</span>
                                    </div>
                                    <div className="flex justify-between p-2 rounded bg-orange-500/10 border border-orange-500/20 text-orange-300">
                                        <span>HIGH (0.60 - 0.80)</span>
                                        <span>Warning / Preparation</span>
                                    </div>
                                    <div className="flex justify-between p-2 rounded bg-rose-500/10 border border-rose-500/20 text-rose-300">
                                        <span>CRITICAL (0.80 - 1.00)</span>
                                        <span>Immediate evacuation</span>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                )}

                {activeTab === 'benchmarks' && (
                    <div className="space-y-6">
                        <div className="flex items-center gap-4 mb-2">
                            <div className="w-12 h-12 rounded-xl bg-purple-500/10 border border-purple-500/20 flex items-center justify-center text-xl">📈</div>
                            <div>
                                <h2 className="text-lg font-bold text-slate-200">Honest Machine Learning Benchmark Summary</h2>
                                <p className="text-xs text-slate-500">Evaluated on untouched test gauges and held-out regions (No test set tuning)</p>
                            </div>
                        </div>

                        {/* Benchmark Tables */}
                        <div className="space-y-4">
                            <div className="flex items-center justify-between">
                                <h3 className="text-sm font-semibold text-cyan-400 uppercase tracking-wider">
                                    1. River Gauge Residual Models (155 Gauges, 36 Features)
                                </h3>
                                <span className="text-xs text-slate-400">Target: Peak Water Level - Danger Level (m)</span>
                            </div>
                            <div className="overflow-x-auto">
                                <table className="w-full text-left text-xs border border-white/10 rounded-lg overflow-hidden">
                                    <thead className="bg-white/5 text-slate-400">
                                        <tr>
                                            <th className="p-3">Model / Baseline</th>
                                            <th className="p-3">Train MAE</th>
                                            <th className="p-3">Val MAE</th>
                                            <th className="p-3">Test MAE</th>
                                            <th className="p-3">Test MedAE</th>
                                            <th className="p-3">Test 95% CI</th>
                                            <th className="p-3">Status</th>
                                        </tr>
                                    </thead>
                                    <tbody className="divide-y divide-white/5 text-slate-300">
                                        <tr className="bg-amber-500/10 font-medium text-amber-200">
                                            <td className="p-3 font-semibold">Primary Baseline: Predict 0 (Crests at Danger)</td>
                                            <td className="p-3">{gbm_gauge.baselines.predict_zero.train_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.predict_zero.val_mae} m</td>
                                            <td className="p-3 font-bold">{gbm_gauge.baselines.predict_zero.test_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.predict_zero.test_med_ae} m</td>
                                            <td className="p-3">[{gbm_gauge.baselines.predict_zero.test_ci[0]}, {gbm_gauge.baselines.predict_zero.test_ci[1]}] m</td>
                                            <td className="p-3 text-amber-400 font-semibold">Primary Baseline</td>
                                        </tr>
                                        <tr className="bg-cyan-500/10 font-medium text-cyan-200">
                                            <td className="p-3">XGBoost (L1 Objective, Tuned)</td>
                                            <td className="p-3">{gbm_gauge.metrics.train.mae} m</td>
                                            <td className="p-3">{gbm_gauge.metrics.val.mae} m</td>
                                            <td className="p-3 font-bold">{gbm_gauge.metrics.test.mae} m</td>
                                            <td className="p-3">{gbm_gauge.metrics.test.med_ae} m</td>
                                            <td className="p-3">[{gbm_gauge.metrics.test.ci_95[0]}, {gbm_gauge.metrics.test.ci_95[1]}] m</td>
                                            <td className="p-3 text-cyan-400 font-semibold">Ties Baseline (p &gt; 0.05)</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3">LightGBM Q50 (Median Quantile)</td>
                                            <td className="p-3">{gbm_gauge.baselines.lightgbm_q50.train_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.lightgbm_q50.val_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.lightgbm_q50.test_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.lightgbm_q50.test_med_ae} m</td>
                                            <td className="p-3">[{gbm_gauge.baselines.lightgbm_q50.test_ci[0]}, {gbm_gauge.baselines.lightgbm_q50.test_ci[1]}] m</td>
                                            <td className="p-3 text-slate-400">Ties Baseline (p &gt; 0.05)</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3">Baseline: Train Mean Excess</td>
                                            <td className="p-3">{gbm_gauge.baselines.train_mean.train_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.train_mean.val_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.train_mean.test_mae} m</td>
                                            <td className="p-3">-</td>
                                            <td className="p-3">[{gbm_gauge.baselines.train_mean.test_ci[0]}, {gbm_gauge.baselines.train_mean.test_ci[1]}] m</td>
                                            <td className="p-3 text-slate-500">Skewed by Outliers</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3">Ridge Regression</td>
                                            <td className="p-3">{gbm_gauge.baselines.ridge.train_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.ridge.val_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.ridge.test_mae} m</td>
                                            <td className="p-3">-</td>
                                            <td className="p-3">[{gbm_gauge.baselines.ridge.test_ci[0]}, {gbm_gauge.baselines.ridge.test_ci[1]}] m</td>
                                            <td className="p-3 text-slate-500">Linear Baseline</td>
                                        </tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>

                        {/* Conformal & Classification Skills */}
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                            <div className="glass-card p-4 rounded-xl border border-white/5 space-y-2">
                                <h4 className="text-xs font-semibold text-purple-400 uppercase tracking-wider">
                                    Conformal Prediction Intervals (80% Nominal)
                                </h4>
                                <div className="text-xs text-slate-300 space-y-1">
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Method:</span>
                                        <span className="font-mono">Split-Conformal GroupKFold</span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Conformal Half-Width (q_conf):</span>
                                        <span className="font-mono">±{gbm_gauge.conformal_prediction_intervals.q_conf_80_m} m</span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Mean Interval Width:</span>
                                        <span className="font-mono">{gbm_gauge.conformal_prediction_intervals.mean_interval_width_m} m</span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Empirical Test Coverage:</span>
                                        <span className="font-mono font-bold text-emerald-400">{gbm_gauge.conformal_prediction_intervals.empirical_test_coverage_pct}%</span>
                                    </div>
                                </div>
                            </div>
                            <div className="glass-card p-4 rounded-xl border border-white/5 space-y-2">
                                <h4 className="text-xs font-semibold text-cyan-400 uppercase tracking-wider">
                                    Danger Exceedance Skill (vs Base Rate)
                                </h4>
                                <div className="text-xs text-slate-300 space-y-1">
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Test Base Rate (No-Skill):</span>
                                        <span className="font-mono text-amber-400">{(gbm_gauge.danger_exceedance_classifier.base_rate_test_no_skill_line * 100).toFixed(1)}%</span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Calibrated Model PR-AUC:</span>
                                        <span className="font-mono font-bold text-cyan-400">{gbm_gauge.danger_exceedance_classifier.model_pr_auc}</span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Skill Above Base Rate:</span>
                                        <span className="font-mono text-emerald-400">+{gbm_gauge.danger_exceedance_classifier.skill_above_base_rate}</span>
                                    </div>
                                    <div className="flex justify-between">
                                        <span className="text-slate-400">Precision @ Top 20% Risk:</span>
                                        <span className="font-mono text-purple-400">{(gbm_gauge.danger_exceedance_classifier.precision_at_top_20pct_risk * 100).toFixed(1)}%</span>
                                    </div>
                                </div>
                            </div>
                        </div>

                        {/* Satellite CNN Benchmarks */}
                        <div className="space-y-4 pt-4">
                            <h3 className="text-sm font-semibold text-blue-400 uppercase tracking-wider">
                                2. Satellite CNN Classifier (Sen1Floods11 446 Chips, Chip-Grouped Split)
                            </h3>
                            <div className="overflow-x-auto">
                                <table className="w-full text-left text-xs border border-white/10 rounded-lg overflow-hidden">
                                    <thead className="bg-white/5 text-slate-400">
                                        <tr>
                                            <th className="p-3">Split</th>
                                            <th className="p-3">Accuracy</th>
                                            <th className="p-3">Precision</th>
                                            <th className="p-3">Recall</th>
                                            <th className="p-3">F1 Score</th>
                                            <th className="p-3">PR-AUC</th>
                                            <th className="p-3">ROC-AUC</th>
                                        </tr>
                                    </thead>
                                    <tbody className="divide-y divide-white/5 text-slate-300">
                                        <tr>
                                            <td className="p-3 font-medium">Train (252 chips)</td>
                                            <td className="p-3">{(cnn_classifier.metrics.train.accuracy * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.train.precision * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.train.recall * 100).toFixed(1)}%</td>
                                            <td className="p-3">{cnn_classifier.metrics.train.f1.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.train.pr_auc.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.train.roc_auc.toFixed(3)}</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3 font-medium">Val (89 chips)</td>
                                            <td className="p-3">{(cnn_classifier.metrics.val.accuracy * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.val.precision * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.val.recall * 100).toFixed(1)}%</td>
                                            <td className="p-3">{cnn_classifier.metrics.val.f1.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.val.pr_auc.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.val.roc_auc.toFixed(3)}</td>
                                        </tr>
                                        <tr className="bg-blue-500/10 text-blue-200 font-semibold">
                                            <td className="p-3 font-medium">Test (88 chips)</td>
                                            <td className="p-3">{(cnn_classifier.metrics.test.accuracy * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.test.precision * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.test.recall * 100).toFixed(1)}%</td>
                                            <td className="p-3">{cnn_classifier.metrics.test.f1.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.test.pr_auc.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.test.roc_auc.toFixed(3)}</td>
                                        </tr>
                                        <tr className="bg-purple-500/10 text-purple-200 font-semibold">
                                            <td className="p-3 font-medium">Bolivia Holdout (15 chips)</td>
                                            <td className="p-3">{(cnn_classifier.metrics.bolivia_holdout.accuracy * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.bolivia_holdout.precision * 100).toFixed(1)}%</td>
                                            <td className="p-3">{(cnn_classifier.metrics.bolivia_holdout.recall * 100).toFixed(1)}%</td>
                                            <td className="p-3">{cnn_classifier.metrics.bolivia_holdout.f1.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.bolivia_holdout.pr_auc.toFixed(3)}</td>
                                            <td className="p-3">{cnn_classifier.metrics.bolivia_holdout.roc_auc.toFixed(3)}</td>
                                        </tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>

                        {/* Known Limitations card (from model_metrics.json) */}
                        {modelMetrics.known_limitations && (
                            <div className="p-4 rounded-xl border border-rose-500/20 bg-rose-500/5 text-slate-300 text-xs space-y-2 mt-4">
                                <div className="font-bold flex items-center gap-2 text-rose-400">
                                    <span>📌</span> Known Limitations
                                </div>
                                <ul className="list-disc list-inside space-y-1 text-slate-400">
                                    {modelMetrics.known_limitations.map((item, idx) => (
                                        <li key={idx}>{item}</li>
                                    ))}
                                </ul>
                            </div>
                        )}

                        {/* Archived models notice */}
                        <div className="p-4 rounded-xl border border-amber-500/20 bg-amber-500/5 text-amber-200 text-xs space-y-2 mt-4">
                            <div className="font-bold flex items-center gap-2 text-amber-400">
                                <span>⚠️</span> Archived Legacy Architectures (Do Not Use in Production)
                            </div>
                            <ul className="list-disc list-inside space-y-1 text-slate-400">
                                {modelMetrics.archived_models.map((m, idx) => (
                                    <li key={idx}>
                                        <strong className="text-slate-200">{m.name}:</strong> {m.reason} <span className="text-slate-500">({m.location})</span>
                                    </li>
                                ))}
                            </ul>
                        </div>
                    </div>
                )}
            </div>
        </div>
    )
}

function ResultCard({ label, value, color }) {
    return (
        <div className="glass-card p-4 flex items-center justify-between" style={{ borderColor: `${color}20` }}>
            <span className="text-xs text-slate-500 uppercase tracking-wider font-medium">{label}</span>
            <span className="text-lg font-bold font-mono" style={{ color }}>{value}</span>
        </div>
    )
}
