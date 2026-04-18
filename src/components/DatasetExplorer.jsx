import React, { useEffect, useState } from 'react';
import { ArrowPathIcon } from '@heroicons/react/24/outline';

export default function DatasetExplorer() {
    const [samples, setSamples] = useState([]);
    const [loading, setLoading] = useState(false);

    useEffect(() => {
        fetchSamples();
    }, []);

    const fetchSamples = async () => {
        setLoading(true);
        try {
            const response = await fetch('http://localhost:8000/dataset/sample?limit=8');
            const data = await response.json();
            setSamples(data);
        } catch (error) {
            console.error('Failed to load dataset samples', error);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
            <div className="flex flex-col md:flex-row md:justify-between md:items-center gap-4 mb-6">
                <div>
                    <h3 className="text-xl font-semibold text-white">MVTec AD Explorer</h3>
                    <p className="text-slate-400 text-sm">
                        Random anomalous samples with ground-truth masks and overlays.
                    </p>
                </div>
                <button
                    onClick={fetchSamples}
                    disabled={loading}
                    className="bg-slate-800 hover:bg-slate-700 text-slate-300 px-4 py-2 rounded-lg text-sm border border-slate-700 transition-colors flex items-center gap-2"
                >
                    <ArrowPathIcon className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
                    Reload Samples
                </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
                {samples.map((sample) => (
                    <div key={`${sample.category}-${sample.filename}`} className="bg-slate-950 rounded-2xl overflow-hidden border border-slate-800">
                        <img src={sample.image} alt={sample.filename} className="w-full h-44 object-cover" />
                        <div className="p-4 space-y-3">
                            <div>
                                <p className="text-white font-medium truncate">{sample.filename}</p>
                                <p className="text-xs text-emerald-400 uppercase tracking-[0.2em] mt-1">
                                    {sample.category} / {sample.defect_type}
                                </p>
                            </div>

                            <div className="grid grid-cols-2 gap-2">
                                {sample.mask ? (
                                    <img src={sample.mask} alt="Ground truth mask" className="w-full h-20 object-contain bg-slate-900 rounded-lg p-1" />
                                ) : (
                                    <div className="w-full h-20 bg-slate-900 rounded-lg grid place-items-center text-xs text-slate-500">
                                        No Mask
                                    </div>
                                )}
                                {sample.overlay ? (
                                    <img src={sample.overlay} alt="Overlay" className="w-full h-20 object-contain bg-slate-900 rounded-lg p-1" />
                                ) : (
                                    <div className="w-full h-20 bg-slate-900 rounded-lg grid place-items-center text-xs text-slate-500">
                                        No Overlay
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>
                ))}

                {loading && samples.length === 0 && [1, 2, 3, 4].map((index) => (
                    <div key={index} className="h-72 bg-slate-800/50 rounded-2xl animate-pulse" />
                ))}
            </div>
        </div>
    );
}
