import React, { useEffect, useState } from 'react';
import {
    CartesianGrid,
    Legend,
    Line,
    LineChart,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from 'recharts';

const MODEL_COLORS = {
    vit: '#34d399',
    unet: '#60a5fa',
    transunet: '#f59e0b',
};

const MODEL_LABELS = {
    vit: 'Vision Transformer',
    unet: 'CNN U-Net',
    transunet: 'TransUNet',
};

function buildChartRows(histories, metricKey) {
    const rows = new Map();

    Object.entries(histories).forEach(([modelKey, history]) => {
        history.forEach((entry) => {
            if (!rows.has(entry.epoch)) {
                rows.set(entry.epoch, { epoch: entry.epoch });
            }

            rows.get(entry.epoch)[modelKey] = entry[metricKey];
        });
    });

    return Array.from(rows.values()).sort((a, b) => a.epoch - b.epoch);
}

function formatScore(value) {
    return value ? `${(value * 100).toFixed(2)}%` : '0.00%';
}

export default function Metrics() {
    const [metricsPayload, setMetricsPayload] = useState({
        main_model: 'vit',
        histories: { vit: [], unet: [], transunet: [] },
        comparison: [],
        available_models: [],
    });

    useEffect(() => {
        fetchMetrics();
        const interval = setInterval(fetchMetrics, 5000);
        return () => clearInterval(interval);
    }, []);

    const fetchMetrics = async () => {
        try {
            const response = await fetch('http://localhost:8000/metrics');
            const data = await response.json();
            setMetricsPayload(data);
        } catch (error) {
            console.error('Failed to fetch metrics', error);
        }
    };

    const { main_model: mainModel, histories, comparison, available_models: availableModels } = metricsPayload;
    const mainSummary = comparison.find((item) => item.model === mainModel);

    const diceRows = buildChartRows(histories, 'val_dice');
    const miouRows = buildChartRows(histories, 'val_miou');
    const lossRows = buildChartRows(histories, 'val_loss');

    const CustomTooltip = ({ active, payload, label }) => {
        if (!active || !payload?.length) {
            return null;
        }

        return (
            <div className="bg-slate-950/95 border border-slate-700 p-3 rounded-xl shadow-2xl">
                <p className="text-slate-300 text-sm mb-2">Epoch {label}</p>
                {payload.map((entry) => (
                    <p key={entry.dataKey} className="text-sm font-medium" style={{ color: entry.color }}>
                        {entry.name}: {typeof entry.value === 'number' ? entry.value.toFixed(4) : entry.value}
                    </p>
                ))}
            </div>
        );
    };

    const renderChart = (title, rows, keyName, formatter = (value) => value.toFixed(4)) => (
        <div className="bg-slate-900 border border-slate-800 p-6 rounded-2xl">
            <h3 className="text-lg font-medium text-white mb-5">{title}</h3>
            <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={rows}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="epoch" stroke="#64748b" />
                        <YAxis stroke="#64748b" tickFormatter={formatter} />
                        <Tooltip content={<CustomTooltip />} />
                        <Legend />
                        {Object.keys(MODEL_LABELS).map((modelKey) => (
                            <Line
                                key={modelKey}
                                type="monotone"
                                dataKey={modelKey}
                                stroke={MODEL_COLORS[modelKey]}
                                strokeWidth={2.5}
                                dot={false}
                                name={MODEL_LABELS[modelKey]}
                                connectNulls
                            />
                        ))}
                    </LineChart>
                </ResponsiveContainer>
            </div>
            <p className="text-slate-500 text-xs mt-4">
                Tracking `{keyName}` across separate training runs on MVTec AD.
            </p>
        </div>
    );

    return (
        <div className="space-y-6">
            <div className="grid grid-cols-2 xl:grid-cols-4 gap-4">
                <StatCard
                    label="Primary Model"
                    value={MODEL_LABELS[mainModel] || 'Vision Transformer'}
                    color="text-emerald-400"
                />
                <StatCard
                    label="Best ViT Dice"
                    value={formatScore(mainSummary?.best_val_dice)}
                    color="text-cyan-400"
                />
                <StatCard
                    label="Best ViT mIoU"
                    value={formatScore(mainSummary?.best_val_miou)}
                    color="text-amber-400"
                />
                <StatCard
                    label="Models Ready"
                    value={`${availableModels.length}/3`}
                    color="text-white"
                />
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
                {comparison.map((row) => (
                    <div key={row.model} className="bg-slate-900 border border-slate-800 rounded-2xl p-5">
                        <div className="flex items-center justify-between mb-4">
                            <h3 className="text-white font-semibold">{row.display_name}</h3>
                            <span
                                className="text-xs px-2 py-1 rounded-full border"
                                style={{ color: MODEL_COLORS[row.model], borderColor: `${MODEL_COLORS[row.model]}55` }}
                            >
                                {row.model === mainModel ? 'Primary' : 'Baseline'}
                            </span>
                        </div>
                        <div className="grid grid-cols-2 gap-3 text-sm">
                            <MetricPill label="Best Dice" value={formatScore(row.best_val_dice)} />
                            <MetricPill label="Best mIoU" value={formatScore(row.best_val_miou)} />
                            <MetricPill label="Test Dice" value={formatScore(row.test_dice)} />
                            <MetricPill label="Epochs" value={String(row.epochs)} />
                        </div>
                    </div>
                ))}
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                {renderChart('Validation Dice Comparison', diceRows, 'val_dice', (value) => `${(value * 100).toFixed(0)}%`)}
                {renderChart('Validation mIoU Comparison', miouRows, 'val_miou', (value) => `${(value * 100).toFixed(0)}%`)}
            </div>

            <div className="grid grid-cols-1 gap-6">
                {renderChart('Validation Loss Comparison', lossRows, 'val_loss')}
            </div>
        </div>
    );
}

function StatCard({ label, value, color }) {
    return (
        <div className="bg-slate-900 border border-slate-800 p-4 rounded-2xl">
            <p className="text-slate-500 text-xs uppercase tracking-wider mb-1">{label}</p>
            <p className={`text-xl md:text-2xl font-bold ${color}`}>{value}</p>
        </div>
    );
}

function MetricPill({ label, value }) {
    return (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
            <p className="text-slate-500 text-xs uppercase tracking-wider mb-1">{label}</p>
            <p className="text-white font-semibold">{value}</p>
        </div>
    );
}
