import React from 'react';
import Metrics from './Metrics';

export default function TrainingViz() {
    return (
        <div className="space-y-6">
            <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5">
                <p className="text-slate-300 leading-relaxed">
                    These charts compare three separate MVTec AD training runs. The Vision Transformer is treated as the
                    primary model, while CNN U-Net and TransUNet act as baselines for Dice and mIoU comparison.
                </p>
            </div>
            <Metrics />
        </div>
    );
}
