import { useState, useRef } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts'
import { predictImage, predictTimeseries } from '../services/api'
import { Link } from 'react-router-dom'
import modelMetrics from '../data/model_metrics.json'

const tabs = [
    { id: 'gbm', label: 'GBM Gauge Forecaster', icon: '📊' },
    { id: 'classifier', label: 'CNN Flood Classifier', icon: '🛰️' },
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
        <div className="p-6 lg:p-8 space-y-6">
            {/* Header */}
            <div>
                <h1 className="text-2xl font-bold gradient-text">AI Model Visualization & Audit</h1>
                <p className="text-sm text-slate-500 mt-1">Leak-free gradient boosting gauge models & calibrated satellite CNN</p>
            </div>
            <Link to="/" className="inline-flex rounded-lg border border-white/10 px-3 py-2 text-sm text-slate-300 hover:border-cyan-500/40">← Back to Dashboard</Link>

            {/* Tabs */}
            <div className="flex gap-2 p-1 bg-white/5 rounded-xl w-fit">
                {tabs.map(tab => (
                    <button
                        key={tab.id}
                        onClick={() => setActiveTab(tab.id)}
                        className={`flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium transition-all duration-200 ${
                            activeTab === tab.id
                                ? 'bg-gradient-to-r from-blue-600/30 to-cyan-500/20 text-blue-400 border border-blue-500/20 shadow-lg'
                                : 'text-slate-400 hover:text-slate-300 hover:bg-white/5'
                        }`}
                    >
                        <span>{tab.icon}</span>
                        {tab.label}
                    </button>
                ))}
            </div>

            {/* Tab Content */}
            <div className="glass-card p-6">
                {activeTab === 'gbm' && (
                    <div className="space-y-6">
                        <div className="flex items-center justify-between mb-4">
                            <div className="flex items-center gap-4">
                                <div className="w-12 h-12 rounded-xl bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center text-xl">📊</div>
                                <div>
                                    <h2 className="text-lg font-bold text-slate-200">GBM River Gauge Forecaster (v4)</h2>
                                    <p className="text-xs text-slate-500">Leak-free XGBoost residual model + LightGBM 80% prediction intervals</p>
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

                        {gbmMetadata && (
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
                                <ResultCard label="Predicted Peak" value={`${gbmMetadata.predictedLevel} m`} color="#06b6d4" />
                                <ResultCard label="Danger Level" value={`${gbmMetadata.dangerLevel} m`} color="#f59e0b" />
                                <ResultCard label="P(Exceed Danger)" value={`${(gbmMetadata.pExceed * 100).toFixed(1)}%`} color={gbmMetadata.pExceed > 0.5 ? '#ef4444' : '#22c55e'} />
                                <ResultCard label="80% Interval" value={`${gbmMetadata.confidenceInterval?.[0]} - ${gbmMetadata.confidenceInterval?.[1]} m`} color="#8b5cf6" />
                            </div>
                        )}

                        <div className="h-72">
                            <ResponsiveContainer width="100%" height="100%">
                                <AreaChart data={gbmForecastData.length > 0 ? gbmForecastData : [
                                    { hour: '+1h', predicted: gbm_gauge.metrics.test.mae + 20, upper: gbm_gauge.metrics.test.mae + 25, lower: gbm_gauge.metrics.test.mae + 15 },
                                    { hour: '+2h', predicted: gbm_gauge.metrics.test.mae + 22, upper: gbm_gauge.metrics.test.mae + 27, lower: gbm_gauge.metrics.test.mae + 17 },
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
                        {forecastError && <p className="text-sm text-rose-400" role="alert">{forecastError}</p>}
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
                            <h3 className="text-sm font-semibold text-cyan-400 uppercase tracking-wider">1. River Gauge Residual Models (INDOFLOODS 155 Gauges)</h3>
                            <div className="overflow-x-auto">
                                <table className="w-full text-left text-xs border border-white/10 rounded-lg overflow-hidden">
                                    <thead className="bg-white/5 text-slate-400">
                                        <tr>
                                            <th className="p-3">Model</th>
                                            <th className="p-3">Train MAE</th>
                                            <th className="p-3">Val MAE</th>
                                            <th className="p-3">Test MAE</th>
                                            <th className="p-3">Test 95% CI</th>
                                            <th className="p-3">Status</th>
                                        </tr>
                                    </thead>
                                    <tbody className="divide-y divide-white/5 text-slate-300">
                                        <tr className="bg-cyan-500/10 font-medium text-cyan-200">
                                            <td className="p-3">{gbm_gauge.name}</td>
                                            <td className="p-3">{gbm_gauge.metrics.train.mae} m</td>
                                            <td className="p-3">{gbm_gauge.metrics.val.mae} m</td>
                                            <td className="p-3 font-bold">{gbm_gauge.metrics.test.mae} m</td>
                                            <td className="p-3">[{gbm_gauge.metrics.test.ci_95[0]}, {gbm_gauge.metrics.test.ci_95[1]}] m</td>
                                            <td className="p-3 text-emerald-400 font-semibold">Active Production</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3">Baseline: Predict 0 (Residual = 0)</td>
                                            <td className="p-3">{gbm_gauge.baselines.predict_zero.train_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.predict_zero.val_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.predict_zero.test_mae} m</td>
                                            <td className="p-3">[{gbm_gauge.baselines.predict_zero.test_ci[0]}, {gbm_gauge.baselines.predict_zero.test_ci[1]}] m</td>
                                            <td className="p-3 text-slate-500">Danger Baseline</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3">Baseline: Train Mean Excess</td>
                                            <td className="p-3">{gbm_gauge.baselines.train_mean.train_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.train_mean.val_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.train_mean.test_mae} m</td>
                                            <td className="p-3">[{gbm_gauge.baselines.train_mean.test_ci[0]}, {gbm_gauge.baselines.train_mean.test_ci[1]}] m</td>
                                            <td className="p-3 text-slate-500">Beaten by GBM (60% gap)</td>
                                        </tr>
                                        <tr>
                                            <td className="p-3">Ridge Regression</td>
                                            <td className="p-3">{gbm_gauge.baselines.ridge.train_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.ridge.val_mae} m</td>
                                            <td className="p-3">{gbm_gauge.baselines.ridge.test_mae} m</td>
                                            <td className="p-3">[{gbm_gauge.baselines.ridge.test_ci[0]}, {gbm_gauge.baselines.ridge.test_ci[1]}] m</td>
                                            <td className="p-3 text-slate-500">Linear Baseline</td>
                                        </tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>

                        <div className="space-y-4 pt-4">
                            <h3 className="text-sm font-semibold text-blue-400 uppercase tracking-wider">2. Satellite CNN Classifier (Sen1Floods11 446 Chips, Chip-Grouped Split)</h3>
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
                                            <td className="p-3 font-medium">Test (90 chips)</td>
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
