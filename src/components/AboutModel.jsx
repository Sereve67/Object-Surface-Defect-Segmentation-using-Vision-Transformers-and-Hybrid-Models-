import React from 'react';

export default function AboutModel() {
    return (
        <div className="space-y-6">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
                <h3 className="text-xl font-semibold text-emerald-400 mb-4">Primary Model: Vision Transformer</h3>
                <p className="text-slate-300 leading-relaxed">
                    The main model is a patch-based Vision Transformer that learns anomaly masks directly from MVTec AD
                    images. It is compared against a CNN U-Net baseline and a hybrid TransUNet so the dashboard can show
                    why the transformer-first approach is preferred.
                </p>

                <div className="mt-6 grid grid-cols-1 md:grid-cols-3 gap-4">
                    <InfoCard label="Task" value="Binary anomaly segmentation" />
                    <InfoCard label="Dataset" value="MVTec AD" />
                    <InfoCard label="Metrics" value="Dice + mIoU" />
                </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <ModelCard
                    title="Vision Transformer"
                    accent="text-emerald-400"
                    description="Patch embeddings feed a transformer encoder, then a lightweight decoder upsamples anomaly masks."
                />
                <ModelCard
                    title="CNN U-Net"
                    accent="text-cyan-400"
                    description="A classic convolutional encoder-decoder baseline that measures how far pure CNNs can go on the same split."
                />
                <ModelCard
                    title="TransUNet"
                    accent="text-amber-400"
                    description="A hybrid model with U-Net skip connections and a transformer bottleneck for long-range reasoning."
                />
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
                <h3 className="text-xl font-semibold text-white mb-4">Training Setup</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm text-slate-300">
                    <InfoCard label="Loss" value="BCEWithLogits + Dice loss" />
                    <InfoCard label="Optimizer" value="AdamW with cosine decay" />
                    <InfoCard label="Input" value="Resized object images with binary masks" />
                    <InfoCard label="Inference" value="Upload an image to predict anomaly coverage and mask overlay" />
                </div>
            </div>
        </div>
    );
}

function ModelCard({ title, accent, description }) {
    return (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
            <h4 className={`text-lg font-semibold mb-3 ${accent}`}>{title}</h4>
            <p className="text-slate-300 leading-relaxed">{description}</p>
        </div>
    );
}

function InfoCard({ label, value }) {
    return (
        <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
            <p className="text-slate-500 text-xs uppercase mb-1 tracking-wider">{label}</p>
            <p className="text-white font-medium">{value}</p>
        </div>
    );
}
