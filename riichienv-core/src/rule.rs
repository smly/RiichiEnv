#[cfg(feature = "python")]
use pyo3::{pyclass, pymethods};
use serde::{Deserialize, Serialize};

use crate::types::MeldType;

#[cfg_attr(
    feature = "python",
    pyclass(module = "riichienv._riichienv", get_all, set_all, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GameRule {
    pub allows_ron_on_ankan_for_kokushi_musou: bool,
    pub is_kokushi_musou_13machi_double: bool,
    pub is_suuankou_tanki_double: bool,
    pub is_junsei_chuurenpoutou_double: bool,
    pub is_daisuushii_double: bool,
    pub yakuman_pao_is_liability_only: bool,
    pub sanchaho_is_draw: bool,

    pub kuikae_forbidden: bool,

    /// Treat the dealer's uninterrupted initial 14 tiles as hand tiles when
    /// recording a discard. This does not change the first-draw win context.
    #[serde(default)]
    pub dealer_first_discard_is_tedashi: bool,

    /// Score a heavenly hand (tenhou) with whichever of the dealer's 14 tiles
    /// gives the highest payment as the winning tile, instead of the last
    /// dealt tile. Mahjong Soul does this, so e.g. Tenhou + Suuankou always
    /// counts as Suuankou Tanki.
    #[serde(default)]
    pub heavenly_hand_picks_best_win_tile: bool,

    /// Reveal a prior open kan's indicator after a following kakan survives chankan.
    #[serde(default)]
    pub chankan_precedes_pending_kan_dora: bool,

    /// Reveal a prior open kan's indicator after a kita survives ron (sanma).
    #[serde(default)]
    pub kita_ron_precedes_pending_kan_dora: bool,

    /// An unclaimed kita aborts after four kans by multiple players if the fourth indicator was already visible.
    #[serde(default)]
    pub kita_after_fourth_kan_aborts: bool,
}

impl Default for GameRule {
    fn default() -> Self {
        Self::default_tenhou()
    }
}

impl GameRule {
    /// Physical tile representatives of the tile kinds forbidden on the discard after a call.
    pub(crate) fn kuikae_discards(&self, meld: MeldType, called: u8, tiles: &[u8]) -> Vec<u8> {
        if !self.kuikae_forbidden || !matches!(meld, MeldType::Chi | MeldType::Pon) {
            return Vec::new();
        }
        let mut forbidden = vec![called];
        if meld == MeldType::Chi {
            let kind = called / 4;
            let contains = |kind| tiles.iter().any(|t| t / 4 == kind);
            if kind % 9 <= 5 && contains(kind + 1) && contains(kind + 2) {
                forbidden.push((kind + 3) * 4);
            } else if kind % 9 >= 3 && contains(kind - 1) && contains(kind - 2) {
                forbidden.push((kind - 3) * 4);
            }
        }
        forbidden
    }

    pub fn default_tenhou() -> Self {
        Self {
            allows_ron_on_ankan_for_kokushi_musou: false,
            is_kokushi_musou_13machi_double: false,
            is_suuankou_tanki_double: false,
            is_junsei_chuurenpoutou_double: false,
            is_daisuushii_double: false,
            yakuman_pao_is_liability_only: false,

            sanchaho_is_draw: true,

            kuikae_forbidden: true,
            dealer_first_discard_is_tedashi: false,
            heavenly_hand_picks_best_win_tile: false,
            chankan_precedes_pending_kan_dora: true,
            kita_ron_precedes_pending_kan_dora: true,
            kita_after_fourth_kan_aborts: true,
        }
    }

    pub fn default_mjsoul() -> Self {
        Self {
            allows_ron_on_ankan_for_kokushi_musou: true,
            is_kokushi_musou_13machi_double: true,
            is_suuankou_tanki_double: true,
            is_junsei_chuurenpoutou_double: true,
            is_daisuushii_double: true,
            yakuman_pao_is_liability_only: true,

            sanchaho_is_draw: false,

            kuikae_forbidden: true,
            dealer_first_discard_is_tedashi: true,
            heavenly_hand_picks_best_win_tile: true,
            chankan_precedes_pending_kan_dora: false,
            kita_ron_precedes_pending_kan_dora: false,
            kita_after_fourth_kan_aborts: false,
        }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl GameRule {
    #[new]
    #[pyo3(signature = (allows_ron_on_ankan_for_kokushi_musou=false, is_kokushi_musou_13machi_double=false, is_suuankou_tanki_double=false, is_junsei_chuurenpoutou_double=false, is_daisuushii_double=false, yakuman_pao_is_liability_only=false, sanchaho_is_draw=false, kuikae_forbidden=true, dealer_first_discard_is_tedashi=false, heavenly_hand_picks_best_win_tile=false, chankan_precedes_pending_kan_dora=false, kita_ron_precedes_pending_kan_dora=false, kita_after_fourth_kan_aborts=false))]
    #[allow(clippy::too_many_arguments)]
    pub fn py_new(
        allows_ron_on_ankan_for_kokushi_musou: bool,
        is_kokushi_musou_13machi_double: bool,
        is_suuankou_tanki_double: bool,
        is_junsei_chuurenpoutou_double: bool,
        is_daisuushii_double: bool,
        yakuman_pao_is_liability_only: bool,
        sanchaho_is_draw: bool,
        kuikae_forbidden: bool,
        dealer_first_discard_is_tedashi: bool,
        heavenly_hand_picks_best_win_tile: bool,
        chankan_precedes_pending_kan_dora: bool,
        kita_ron_precedes_pending_kan_dora: bool,
        kita_after_fourth_kan_aborts: bool,
    ) -> Self {
        Self {
            allows_ron_on_ankan_for_kokushi_musou,
            is_kokushi_musou_13machi_double,
            is_suuankou_tanki_double,
            is_junsei_chuurenpoutou_double,
            is_daisuushii_double,
            yakuman_pao_is_liability_only,
            sanchaho_is_draw,
            kuikae_forbidden,
            dealer_first_discard_is_tedashi,
            heavenly_hand_picks_best_win_tile,
            chankan_precedes_pending_kan_dora,
            kita_ron_precedes_pending_kan_dora,
            kita_after_fourth_kan_aborts,
        }
    }

    #[staticmethod]
    #[pyo3(name = "default_tenhou")]
    pub fn py_default_tenhou() -> Self {
        Self::default_tenhou()
    }

    #[staticmethod]
    #[pyo3(name = "default_mjsoul")]
    pub fn py_default_mjsoul() -> Self {
        Self::default_mjsoul()
    }

    fn __repr__(&self) -> String {
        format!(
            "GameRule(allows_ron_on_ankan_for_kokushi_musou={}, is_kokushi_musou_13machi_double={}, is_suuankou_tanki_double={}, is_junsei_chuurenpoutou_double={}, is_daisuushii_double={}, yakuman_pao_is_liability_only={}, sanchaho_is_draw={}, kuikae_forbidden={}, dealer_first_discard_is_tedashi={}, heavenly_hand_picks_best_win_tile={}, chankan_precedes_pending_kan_dora={}, kita_ron_precedes_pending_kan_dora={}, kita_after_fourth_kan_aborts={})",
            self.allows_ron_on_ankan_for_kokushi_musou,
            self.is_kokushi_musou_13machi_double,
            self.is_suuankou_tanki_double,
            self.is_junsei_chuurenpoutou_double,
            self.is_daisuushii_double,
            self.yakuman_pao_is_liability_only,
            self.sanchaho_is_draw,
            self.kuikae_forbidden,
            self.dealer_first_discard_is_tedashi,
            self.heavenly_hand_picks_best_win_tile,
            self.chankan_precedes_pending_kan_dora,
            self.kita_ron_precedes_pending_kan_dora,
            self.kita_after_fourth_kan_aborts,
        )
    }
}
