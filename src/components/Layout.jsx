import React, { useState } from 'react';
import {
    ChartBarIcon,
    DocumentMagnifyingGlassIcon,
    HomeIcon,
    InformationCircleIcon,
    PhotoIcon,
} from '@heroicons/react/24/outline';
import { cn } from '../lib/utils';
import AboutModel from './AboutModel';
import DatasetExplorer from './DatasetExplorer';
import Metrics from './Metrics';
import TrainingViz from './TrainingViz';
import UploadPredict from './UploadPredict';

export default function Layout() {
    const [activeTab, setActiveTab] = useState('predict');

    const tabs = [
        { id: 'predict', name: 'Upload & Segment', icon: PhotoIcon, component: UploadPredict },
        { id: 'performance', name: 'Model Comparison', icon: ChartBarIcon, component: Metrics },
        { id: 'training', name: 'Training Curves', icon: HomeIcon, component: TrainingViz },
        { id: 'dataset', name: 'MVTec Explorer', icon: DocumentMagnifyingGlassIcon, component: DatasetExplorer },
        { id: 'about', name: 'About Models', icon: InformationCircleIcon, component: AboutModel },
    ];

    const ActiveComponent = tabs.find((tab) => tab.id === activeTab)?.component || UploadPredict;

    return (
        <div className="flex min-h-screen bg-slate-950 text-slate-200 font-sans overflow-hidden">
            <aside className="w-72 bg-slate-900 border-r border-slate-800 flex flex-col">
                <div className="p-6 border-b border-slate-800">
                    <div className="flex items-center gap-3">
                        <div className="w-11 h-11 bg-gradient-to-br from-emerald-400 to-cyan-500 rounded-2xl flex items-center justify-center shadow-lg shadow-emerald-900/20">
                            <span className="text-white font-bold text-xl">V</span>
                        </div>
                        <div>
                            <h1 className="font-bold text-lg tracking-tight text-white">VisionForge AD</h1>
                            <p className="text-xs text-slate-400">MVTec anomaly segmentation lab</p>
                        </div>
                    </div>
                </div>

                <nav className="flex-1 p-4 space-y-1">
                    {tabs.map((tab) => (
                        <button
                            key={tab.id}
                            onClick={() => setActiveTab(tab.id)}
                            className={cn(
                                'w-full flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-medium transition-all duration-200',
                                activeTab === tab.id
                                    ? 'bg-slate-800 text-emerald-400 shadow-sm ring-1 ring-slate-700'
                                    : 'text-slate-400 hover:bg-slate-800/50 hover:text-slate-200',
                            )}
                        >
                            <tab.icon className="w-5 h-5" />
                            {tab.name}
                        </button>
                    ))}
                </nav>

                <div className="p-4 border-t border-slate-800">
                    <div className="bg-slate-900/50 rounded-xl p-4 border border-slate-800 space-y-3">
                        <div>
                            <p className="text-xs text-slate-500 uppercase tracking-wider mb-1">Primary Stack</p>
                            <p className="text-sm text-white font-medium">ViT vs U-Net vs TransUNet</p>
                        </div>
                        <div>
                            <p className="text-xs text-slate-500 uppercase tracking-wider mb-1">Dataset</p>
                            <p className="text-sm text-emerald-400 font-medium">MVTec AD</p>
                        </div>
                        <div>
                            <p className="text-xs text-slate-500 uppercase tracking-wider mb-1">Goal</p>
                            <p className="text-sm text-slate-300">Compare Dice and mIoU while serving upload-based masks.</p>
                        </div>
                    </div>
                </div>
            </aside>

            <main className="flex-1 overflow-y-auto bg-slate-950 relative">
                <div className="absolute inset-x-0 top-0 h-96 bg-gradient-to-b from-slate-900 to-transparent pointer-events-none" />
                <div className="absolute -top-20 right-0 w-[32rem] h-[32rem] bg-emerald-500/10 blur-3xl rounded-full pointer-events-none" />

                <div className="relative p-8 max-w-7xl mx-auto min-h-full">
                    <header className="mb-8">
                        <h2 className="text-3xl font-bold text-white tracking-tight">
                            {tabs.find((tab) => tab.id === activeTab)?.name}
                        </h2>
                        <p className="text-slate-400 mt-1">
                            Binary anomaly segmentation on MVTec AD with a Vision Transformer primary model.
                        </p>
                    </header>

                    <div className="animate-fade-in-up">
                        <ActiveComponent />
                    </div>
                </div>
            </main>
        </div>
    );
}
