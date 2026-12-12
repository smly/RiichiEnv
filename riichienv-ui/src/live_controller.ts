import type { LiveViewer } from './live_viewer';

/**
 * Controller for live game mode.
 *
 * Unlike ReplayController, this does not support step-back or auto-play,
 * since events arrive in real-time from an external source.
 */
export class LiveController {
    viewer: LiveViewer;

    constructor(viewer: LiveViewer) {
        this.viewer = viewer;
    }

    setupKeyboardControls(target: HTMLElement | Window) {
        const onKey = (e: Event) => {
            if (!(e instanceof KeyboardEvent) || e.defaultPrevented) return;
            // In live mode, arrow keys change viewpoint instead of stepping
            if (e.key === 'ArrowRight') {
                this.cycleViewpoint(1);
            }
            if (e.key === 'ArrowLeft') {
                this.cycleViewpoint(-1);
            }
        };
        target.addEventListener('keydown', onKey);
        return () => target.removeEventListener('keydown', onKey);
    }

    private cycleViewpoint(delta: number) {
        const current = this.viewer.renderer.viewpoint;
        const pc = this.viewer.gameState.config.playerCount;
        const next = (current + delta + pc) % pc;
        this.viewer.setViewpoint(next);
    }

    toggleLog(btn: HTMLElement, panel: HTMLElement) {
        const display = panel.style.display;
        if (display === 'none' || !display) {
            panel.style.display = 'block';
            btn.classList.add('active-btn');
        } else {
            panel.style.display = 'none';
            btn.classList.remove('active-btn');
        }
    }
}
