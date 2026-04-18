import React, { useEffect, useRef, useState } from 'react';
import { ArrowUpTrayIcon, SparklesIcon, XMarkIcon } from '@heroicons/react/24/outline';
import { cn } from '../lib/utils';

const MODEL_LABELS = {
    vit: 'Vision Transformer',
    unet: 'CNN U-Net',
    transunet: 'TransUNet',
};

export default function UploadPredict() {
    const [file, setFile] = useState(null);
    const [preview, setPreview] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [models, setModels] = useState([]);
    const [selectedModel, setSelectedModel] = useState('vit');
    const fileInputRef = useRef(null);

    useEffect(() => {
        fetchModels();
    }, []);

    const fetchModels = async () => {
        try {
            const response = await fetch('http://localhost:8000/models');
            const data = await response.json();
            setModels(data);
        } catch (error) {
            console.error('Failed to load models', error);
        }
    };

    const handleFileChange = (event) => {
        const selected = event.target.files[0];
        if (selected) {
            setFile(selected);
            setPreview(URL.createObjectURL(selected));
            setResult(null);
        }
    };

    const handlePredict = async () => {
        if (!file) {
            return;
        }

        setLoading(true);
        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch(`http://localhost:8000/predict?model=${selectedModel}`, {
                method: 'POST',
                body: formData,
            });
            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.detail || 'Prediction failed');
            }
            setResult(data);
        } catch (error) {
            console.error('Error predicting:', error);
            alert(error.message || 'Prediction failed. Ensure the backend and model weights are ready.');
        } finally {
            setLoading(false);
        }
    };

    const loadedModelCount = models.filter((model) => model.loaded).length;
    const selectedModelReady = models.find((item) => item.model === selectedModel)?.loaded;

    return (
        <div className="grid grid-cols-1 xl:grid-cols-[1.05fr_0.95fr] gap-8 h-full">
            <div className="space-y-6">
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5">
                    <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
                        <div>
                            <h3 className="text-white text-lg font-semibold">Inference Model</h3>
                            <p className="text-slate-400 text-sm">
                                Vision Transformer is the default primary model for MVTec anomaly masking.
                            </p>
                        </div>
                        <div className="text-sm text-slate-400">
                            Loaded models: <span className="text-emerald-400 font-semibold">{loadedModelCount}/3</span>
                        </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-5">
                        {Object.keys(MODEL_LABELS).map((modelKey) => {
                            const isLoaded = models.find((item) => item.model === modelKey)?.loaded;
                            return (
                                <button
                                    key={modelKey}
                                    onClick={() => setSelectedModel(modelKey)}
                                    className={cn(
                                        'rounded-xl border p-4 text-left transition-all',
                                        selectedModel === modelKey
                                            ? 'border-emerald-500 bg-emerald-500/10 shadow-lg shadow-emerald-900/10'
                                            : 'border-slate-800 bg-slate-950 hover:border-slate-700',
                                    )}
                                >
                                    <p className="text-white font-medium">{MODEL_LABELS[modelKey]}</p>
                                    <p className={`text-xs mt-1 ${isLoaded ? 'text-emerald-400' : 'text-amber-400'}`}>
                                        {isLoaded ? 'Ready for inference' : 'Weights not found yet'}
                                    </p>
                                </button>
                            );
                        })}
                    </div>
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 flex flex-col items-center justify-center min-h-[360px] shadow-xl relative overflow-hidden group">
                    <div className="absolute inset-0 bg-gradient-to-tr from-emerald-500/5 to-cyan-500/5 opacity-0 group-hover:opacity-100 transition-opacity duration-500" />

                    {!preview ? (
                        <div
                            onClick={() => fileInputRef.current?.click()}
                            className="text-center cursor-pointer space-y-4 p-8 rounded-xl border-2 border-dashed border-slate-700 hover:border-emerald-500/50 hover:bg-slate-800/50 transition-all duration-300 w-full max-w-sm"
                        >
                            <div className="w-16 h-16 bg-slate-800 rounded-full flex items-center justify-center mx-auto mb-4 group-hover:scale-110 transition-transform">
                                <ArrowUpTrayIcon className="w-8 h-8 text-emerald-400" />
                            </div>
                            <h3 className="text-xl font-medium text-white">Upload MVTec Object Image</h3>
                            <p className="text-slate-400 text-sm">Use any object image to generate an anomaly mask.</p>
                            <p className="text-xs text-slate-500">Supports JPG, PNG</p>
                        </div>
                    ) : (
                        <div className="relative w-full h-full flex items-center justify-center">
                            <img src={preview} alt="Preview" className="max-h-[320px] rounded-lg shadow-2xl z-10 object-contain" />
                            <button
                                onClick={() => {
                                    setFile(null);
                                    setPreview(null);
                                    setResult(null);
                                }}
                                className="absolute top-2 right-2 p-2 bg-slate-900/80 backdrop-blur text-white rounded-full hover:bg-red-500/20 hover:text-red-400 transition-colors z-20"
                            >
                                <XMarkIcon className="w-5 h-5" />
                            </button>
                        </div>
                    )}

                    <input
                        type="file"
                        ref={fileInputRef}
                        onChange={handleFileChange}
                        className="hidden"
                        accept="image/*"
                    />
                </div>

                <button
                    onClick={handlePredict}
                    disabled={!file || loading || !selectedModelReady}
                    className={cn(
                        'w-full py-4 rounded-xl font-bold text-lg shadow-lg transition-all duration-300 flex items-center justify-center gap-2',
                        !file || loading || !selectedModelReady
                            ? 'bg-slate-800 text-slate-500 cursor-not-allowed'
                            : 'bg-gradient-to-r from-emerald-500 to-cyan-500 text-white hover:shadow-emerald-500/25 hover:scale-[1.01]',
                    )}
                >
                    {loading ? (
                        <>
                            <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                            Running {MODEL_LABELS[selectedModel]}...
                        </>
                    ) : (
                        <>
                            <SparklesIcon className="w-6 h-6" />
                            Generate Anomaly Mask
                        </>
                    )}
                </button>
            </div>

            <div
                className={cn(
                    'bg-slate-900 border border-slate-800 rounded-2xl p-8 flex flex-col shadow-xl transition-all duration-500',
                    result ? 'opacity-100 translate-x-0' : 'opacity-70 translate-x-3',
                )}
            >
                <h3 className="text-xl font-semibold text-white mb-6 flex items-center gap-2">
                    <span className="w-2 h-6 bg-emerald-500 rounded-full" />
                    Inference Results
                </h3>

                {result ? (
                    <div className="space-y-6">
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            <ResultPanel title="Predicted Mask" image={result.mask_image} badge="MASK" />
                            <ResultPanel title="Overlay" image={result.overlay_image} badge="OVERLAY" />
                        </div>

                        <div className="grid grid-cols-2 gap-4">
                            <MetricCard label="Model" value={result.model_name} accent="text-emerald-400" />
                            <MetricCard
                                label="Prediction"
                                value={result.is_anomalous ? 'Anomaly detected' : 'No anomaly detected'}
                                accent={result.is_anomalous ? 'text-amber-400' : 'text-cyan-400'}
                            />
                            <MetricCard label="Anomaly Score" value={(result.anomaly_score * 100).toFixed(2) + '%'} accent="text-white" />
                            <MetricCard
                                label="Mask Coverage"
                                value={(result.anomaly_area_ratio * 100).toFixed(2) + '%'}
                                accent="text-white"
                            />
                        </div>

                        <div className="bg-slate-950 border border-slate-800 rounded-2xl p-5">
                            <h4 className="text-sm font-medium text-slate-400 uppercase tracking-wider mb-4">
                                Dataset-Level Metrics for This Model
                            </h4>
                            <div className="grid grid-cols-2 gap-4">
                                <MetricCard
                                    label="Best Val Dice"
                                    value={((result.dataset_metrics?.best_val_dice || 0) * 100).toFixed(2) + '%'}
                                    accent="text-emerald-400"
                                />
                                <MetricCard
                                    label="Best Val mIoU"
                                    value={((result.dataset_metrics?.best_val_miou || 0) * 100).toFixed(2) + '%'}
                                    accent="text-cyan-400"
                                />
                                <MetricCard
                                    label="Test Dice"
                                    value={((result.dataset_metrics?.test_dice || 0) * 100).toFixed(2) + '%'}
                                    accent="text-amber-400"
                                />
                                <MetricCard
                                    label="Test mIoU"
                                    value={((result.dataset_metrics?.test_miou || 0) * 100).toFixed(2) + '%'}
                                    accent="text-white"
                                />
                            </div>
                        </div>
                    </div>
                ) : (
                    <div className="flex-1 flex flex-col items-center justify-center text-slate-600 space-y-4">
                        <SparklesIcon className="w-16 h-16 opacity-20" />
                        <p>Upload an image to preview anomaly masks and model metrics.</p>
                    </div>
                )}
            </div>
        </div>
    );
}

function ResultPanel({ title, image, badge }) {
    return (
        <div className="relative rounded-2xl overflow-hidden border border-slate-800 bg-black/40 p-3">
            <img src={image} alt={title} className="w-full h-56 object-contain rounded-xl" />
            <div className="absolute top-6 left-6 bg-black/70 backdrop-blur px-3 py-1 rounded-full text-xs font-mono text-emerald-400 border border-emerald-500/30">
                {badge}
            </div>
        </div>
    );
}

function MetricCard({ label, value, accent }) {
    return (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
            <p className="text-slate-500 text-xs uppercase tracking-wider mb-1">{label}</p>
            <p className={`font-semibold ${accent}`}>{value}</p>
        </div>
    );
}
