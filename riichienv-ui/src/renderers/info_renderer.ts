import type { I18n } from '../i18n/index';
import { TileRenderer } from './tile_renderer';

export class InfoRenderer {
    static renderPlayerInfo(
        kitaCount: number,
        index: number,
        viewpoint: number,
        currentActor: number,
        onViewpointChange: ((idx: number) => void) | null,
        i18n: I18n,
        playerName?: string,
    ): HTMLElement {
        const infoBox = document.createElement('div');
        infoBox.className = 'player-info-box';
        if (index === viewpoint) {
            infoBox.classList.add('active-viewpoint');
        }

        // Positioning: Absolute relative to pDiv
        Object.assign(infoBox.style, {
            position: 'absolute',
            // Leave the third discard row free to extend past six tiles.
            top: kitaCount > 0 ? '10px' : '30px',
            left: '50%',
            transform: 'translateX(140px)',
            marginLeft: '0',
        });

        const nameDiv = document.createElement('div');
        Object.assign(nameDiv.style, {
            fontSize: '1.2em',
            fontWeight: 'bold',
            marginBottom: '4px',
            color: 'white',
        });
        nameDiv.textContent = playerName || `Player${index}`;
        infoBox.appendChild(nameDiv);

        if (kitaCount > 0) {
            const kita = document.createElement('div');
            kita.className = 'kita-display-2d';
            kita.setAttribute('role', 'img');
            kita.setAttribute('aria-label', `${i18n.call('kita')} ×${kitaCount}`);
            kita.appendChild(TileRenderer.getTileElement('N'));
            if (kitaCount > 1) kita.append(`×${kitaCount}`);
            infoBox.appendChild(kita);
        }

        // Blinking Bar for Active Player
        if (index === currentActor) {
            const bar = document.createElement('div');
            bar.className = 'active-player-bar';
            infoBox.appendChild(bar);
        }

        if (onViewpointChange) {
            infoBox.onclick = (e) => {
                e.stopPropagation();
                onViewpointChange(index);
            };
        } else {
            infoBox.style.pointerEvents = 'none';
        }

        return infoBox;
    }
}
