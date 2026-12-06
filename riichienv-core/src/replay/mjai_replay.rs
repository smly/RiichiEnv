#[cfg(feature = "python")]
use flate2::read::GzDecoder;
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
#[cfg(feature = "python")]
use std::fs::File;
#[cfg(feature = "python")]
use std::io::{BufRead, BufReader};
#[cfg(feature = "python")]
use std::sync::Arc;

#[cfg(feature = "python")]
use crate::parser::mjai_to_tid;
#[cfg(feature = "python")]
use crate::replay::{Action, HuleData, LogKyoku};
#[cfg(feature = "python")]
use crate::types::MeldType;

#[cfg(feature = "python")]
fn parse_mjai_tile(s: &str) -> u8 {
    mjai_to_tid(s).unwrap_or(0)
}

#[cfg(feature = "python")]
#[pyclass]
pub struct MjaiReplay {
    pub rounds: Vec<LogKyoku>,
}

#[cfg(feature = "python")]
#[derive(Debug)]
#[pyclass]
pub struct KyokuIterator {
    game: Py<MjaiReplay>,
    index: usize,
    len: usize,
}

#[cfg(feature = "python")]
#[pymethods]
impl KyokuIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<LogKyoku> {
        if slf.index >= slf.len {
            return None;
        }

        let kyoku = {
            let game = slf.game.borrow(slf.py());
            game.rounds[slf.index].clone()
        };
        slf.index += 1;

        Some(kyoku)
    }
}

pub(crate) const NINE_TERMINALS_DRAW: &str = "kyushu_kyuhai";

pub(crate) const FOUR_KAN_DRAW: &str = "suukansanra";

/// Older RiichiEnv callers may still pass the previous four-kan draw reason.
pub(crate) fn canonical_draw_reason(reason: &str) -> &str {
    match reason {
        "suukansansen" => FOUR_KAN_DRAW,
        _ => reason,
    }
}

/// Accept `start_game.id` as an integer or a string.
fn seat_id<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Id {
        Number(u64),
        Text(String),
    }
    Ok(Option::<Id>::deserialize(deserializer)?.map(|id| match id {
        Id::Number(n) => n.to_string(),
        Id::Text(s) => s,
    }))
}

// MJAI Event Definitions
#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(tag = "type")]
pub enum MjaiEvent {
    #[serde(rename = "start_game")]
    StartGame {
        names: Option<Vec<String>>,
        /// The receiving seat. mjai sends an integer; some logs carry a string.
        #[serde(default, deserialize_with = "seat_id")]
        id: Option<String>,
    },
    #[serde(rename = "start_kyoku")]
    StartKyoku {
        bakaze: String,
        kyoku: u8,
        honba: u8,
        #[serde(alias = "kyotaku")]
        kyoutaku: u8,
        oya: u8,
        scores: Vec<i32>,
        dora_marker: String,
        tehais: Vec<Vec<String>>,
    },
    #[serde(rename = "tsumo")]
    Tsumo { actor: usize, pai: String },
    #[serde(rename = "dahai")]
    Dahai {
        actor: usize,
        pai: String,
        tsumogiri: bool,
    },
    #[serde(rename = "pon")]
    Pon {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "chi")]
    Chi {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "kan", alias = "daiminkan")]
    Kan {
        actor: usize,
        target: usize,
        pai: String,
        consumed: Vec<String>,
    },
    #[serde(rename = "kakan")]
    Kakan { actor: usize, pai: String },
    #[serde(rename = "ankan")]
    Ankan { actor: usize, consumed: Vec<String> },
    #[serde(rename = "dora")]
    Dora { dora_marker: String },
    #[serde(rename = "reach")]
    Reach { actor: usize },
    #[serde(rename = "reach_accepted")]
    ReachAccepted { actor: usize },
    #[serde(rename = "hora")]
    Hora {
        actor: usize,
        target: usize,
        pai: Option<String>, // Winning tile (optional in some logs)
        #[serde(alias = "ura_markers")]
        uradora_markers: Option<Vec<String>>,
        #[serde(default)]
        yaku: Option<Vec<(String, u32)>>, // List of [yaku_name, han_value]
        fu: Option<u32>,
        han: Option<u32>,
        #[serde(default)]
        scores: Option<Vec<i32>>, // Scores after this event
        #[serde(alias = "deltas")]
        delta: Option<Vec<i32>>,
    },
    #[serde(rename = "ryukyoku")]
    Ryukyoku {
        #[serde(skip_serializing_if = "Option::is_none")]
        actor: Option<usize>,
        reason: Option<String>,
        tehais: Option<Vec<Vec<String>>>, // Revealed hands
        #[serde(alias = "deltas")]
        delta: Option<Vec<i32>>,
        scores: Option<Vec<i32>>,
    },
    #[serde(rename = "kita")]
    Kita { actor: usize },
    #[serde(rename = "end_game")]
    EndGame,
    #[serde(rename = "end_kyoku")]
    EndKyoku,
    #[serde(other)]
    Other,
}

impl MjaiEvent {
    /// Apply one settlement to the balances left by reach_accepted and any earlier hora.
    pub(crate) fn apply_terminal_scores<const N: usize>(
        &self,
        players: [(&mut i32, &mut i32); N], // (score, cumulative settlement delta)
        riichi_sticks: &mut u32,
    ) {
        let (scores, deltas) = match self {
            Self::Hora { scores, delta, .. } | Self::Ryukyoku { scores, delta, .. } => {
                (scores, delta)
            }
            _ => return,
        };
        // A sanma log may include a fourth, unused seat. Require all active seats.
        let scores = scores.as_deref().and_then(|v| v.first_chunk::<N>());
        let deltas = deltas.as_deref().and_then(|v| v.first_chunk::<N>());
        let Some(values) = scores.or(deltas) else {
            return;
        };

        let mut settled = [(0, 0); N];
        for (i, (score, round_delta)) in players.iter().enumerate() {
            let current = i64::from(**score);
            let value = i64::from(values[i]);
            let delta = if scores.is_some() {
                value - current
            } else {
                value
            };
            // Validate every seat before applying any part of the settlement.
            let (Ok(total), Ok(net)) = (
                (current + delta).try_into(),
                (i64::from(**round_delta) + delta).try_into(),
            ) else {
                return;
            };
            settled[i] = (total, net);
        }
        for ((score, round_delta), (total, net)) in players.into_iter().zip(settled) {
            *score = total;
            *round_delta = net;
        }
        if matches!(self, Self::Hora { .. }) {
            *riichi_sticks = 0;
        }
    }
}

#[cfg(feature = "python")]
struct KyokuBuilder {
    actions: Vec<Action>,
    scores: Vec<i32>,
    end_scores: Vec<i32>,
    hands: Vec<Vec<u8>>,
    doras: Vec<u8>,
    chang: u8,
    ju: u8,
    ben: u8,
    liqibang: u8,
    left_tile_count: u8,
    ura_doras: Vec<u8>,
    rule: crate::rule::GameRule,

    // Internal tracking
    liqi_flags: Vec<bool>, // Who has declared reach (to set `is_liqi` on discard)
    wliqi_flags: Vec<bool>, // Who has effectively achieved Double Riichi
    reach_accepted: Vec<bool>,
    reached: Vec<bool>, // Tracks if player declared reach (for riichi cost in end_scores)
    first_discard: Vec<bool>,
    has_calls: bool,
    pending_hule: Vec<HuleData>, // Buffer for batching consecutive hora events (double/triple ron)
}

#[cfg(feature = "python")]
impl KyokuBuilder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        bakaze: String,
        kyoku: u8,
        honba: u8,
        kyoutaku: u8,
        scores: Vec<i32>,
        dora_marker: String,
        tehais: Vec<Vec<String>>,
        rule: crate::rule::GameRule,
    ) -> Self {
        let chang = match bakaze.as_str() {
            "S" => 1,
            "W" => 2,
            "N" => 3,
            _ => 0, // "E" or default
        };
        let ju = kyoku - 1;

        let np = scores.len();
        let mut hands = vec![Vec::new(); np];
        for (i, tehai_strs) in tehais.iter().enumerate() {
            if i < np {
                hands[i] = tehai_strs.iter().map(|s| parse_mjai_tile(s)).collect();
            }
        }

        let first_dora = parse_mjai_tile(&dora_marker);
        let end_scores = scores.clone();

        // Standard tile counts: 4p = 136, 3p = 108 (excludes 2m-8m)
        // left_tile_count = total - non_drawable_reserve(14) - dealt(13*np)
        let left_tile_count = if np == 3 { 55u8 } else { 70u8 };

        KyokuBuilder {
            actions: Vec::new(),
            scores,
            end_scores,
            hands,
            doras: vec![first_dora],
            chang,
            ju,
            ben: honba,
            liqibang: kyoutaku,
            left_tile_count,
            ura_doras: Vec::new(),
            rule,
            liqi_flags: vec![false; np],
            wliqi_flags: vec![false; np],
            reach_accepted: vec![false; np],
            reached: vec![false; np],
            first_discard: vec![true; np],
            has_calls: false,
            pending_hule: Vec::new(),
        }
    }

    fn nine_terminals_seat(&self, actor: Option<usize>) -> PyResult<usize> {
        // Older MJAI logs omit the declaring seat. Use the opening hand or most recent draw.
        let seat = actor.or_else(|| {
            let last = self
                .actions
                .iter()
                .rev()
                .find(|action| !matches!(action, Action::Dora { .. } | Action::Other(_)));
            match last {
                Some(Action::DealTile { seat, .. }) => Some(*seat),
                None => self.hands.iter().position(|hand| hand.len() == 14),
                _ => None,
            }
        });
        super::validate_nine_terminals_seat(seat, self.hands.len()).map_err(PyValueError::new_err)
    }

    fn flush_pending_hule(&mut self) {
        if !self.pending_hule.is_empty() {
            let hules = std::mem::take(&mut self.pending_hule);
            self.actions.push(Action::Hule { hules });
        }
    }

    fn build(mut self) -> LogKyoku {
        self.flush_pending_hule();
        LogKyoku {
            scores: self.scores,
            end_scores: self.end_scores,
            doras: self.doras,
            ura_doras: self.ura_doras,
            hands: self.hands,
            chang: self.chang,
            ju: self.ju,
            ben: self.ben,
            liqibang: self.liqibang,
            left_tile_count: self.left_tile_count,
            wliqi: self.wliqi_flags,
            paishan: None, // MJAI usually doesn't have full paishan
            actions: Arc::from(self.actions),
            recorded_actions: None,
            rule: self.rule,
            game_end_scores: None,
        }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl MjaiReplay {
    #[staticmethod]
    #[pyo3(signature = (path, rule=None))]
    pub fn from_jsonl(path: String, rule: Option<String>) -> PyResult<Self> {
        let game_rule = match rule.as_deref() {
            Some("tenhou") => crate::rule::GameRule::default_tenhou(),
            Some("mjsoul") => crate::rule::GameRule::default_mjsoul(),
            None => crate::rule::GameRule::default_tenhou(),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "Unknown rule: '{}'. Expected 'tenhou' or 'mjsoul'",
                    other
                )));
            }
        };

        let file = File::open(&path)
            .map_err(|e| PyValueError::new_err(format!("Failed to open file: {}", e)))?;
        let mut buf_reader = BufReader::new(file);

        // Detect gzip by magic bytes (0x1f 0x8b) instead of extension
        let is_gzip = {
            let buf = buf_reader
                .fill_buf()
                .map_err(|e| PyValueError::new_err(format!("Failed to peek file: {}", e)))?;
            buf.len() >= 2 && buf[0] == 0x1f && buf[1] == 0x8b
        };

        let reader: Box<dyn BufRead> = if is_gzip {
            let decoder = GzDecoder::new(buf_reader);
            Box::new(BufReader::new(decoder))
        } else {
            Box::new(buf_reader)
        };

        let mut rounds = Vec::new();
        let mut builder: Option<KyokuBuilder> = None;

        for line in reader.lines() {
            let line = line.map_err(|e| PyValueError::new_err(format!("Read error: {}", e)))?;
            if line.trim().is_empty() {
                continue;
            }
            let event: MjaiEvent = serde_json::from_str(&line)
                .map_err(|e| PyValueError::new_err(format!("Parse error: {}", e)))?;

            match event {
                MjaiEvent::StartKyoku {
                    bakaze,
                    kyoku,
                    honba,
                    kyoutaku,
                    scores,
                    dora_marker,
                    tehais,
                    ..
                } => {
                    // Start new LogKyoku
                    if let Some(b) = builder.take() {
                        rounds.push(b.build());
                    }
                    builder = Some(KyokuBuilder::new(
                        bakaze,
                        kyoku,
                        honba,
                        kyoutaku,
                        scores,
                        dora_marker,
                        tehais,
                        game_rule,
                    ));
                }
                MjaiEvent::EndKyoku | MjaiEvent::EndGame => {
                    if let Some(b) = builder.take() {
                        rounds.push(b.build());
                    }
                }
                _ => {
                    if let Some(ref mut b) = builder {
                        Self::process_event(b, event)?;
                    }
                }
            }
        }

        // Final flush if unexpected end
        if let Some(b) = builder.take() {
            rounds.push(b.build());
        }

        // For all non-final rounds, the next round's start scores are the
        // authoritative post-round scores.
        for i in 0..rounds.len().saturating_sub(1) {
            rounds[i].end_scores = rounds[i + 1].scores.clone();
        }

        Ok(MjaiReplay { rounds })
    }

    fn num_rounds(&self) -> usize {
        self.rounds.len()
    }

    fn take_kyokus(slf: Py<Self>, py: Python<'_>) -> PyResult<KyokuIterator> {
        let logs_len = slf.borrow(py).rounds.len();
        Ok(KyokuIterator {
            game: slf,
            index: 0,
            len: logs_len,
        })
    }
}

#[cfg(feature = "python")]
impl MjaiReplay {
    fn process_event(builder: &mut KyokuBuilder, event: MjaiEvent) -> PyResult<()> {
        // Flush pending hora batch before any non-Hora event
        if !matches!(event, MjaiEvent::Hora { .. }) {
            builder.flush_pending_hule();
        }

        match event {
            MjaiEvent::Tsumo { actor, pai } => {
                let tile = parse_mjai_tile(&pai);
                builder.actions.push(Action::DealTile {
                    seat: actor,
                    tile,
                    doras: None,
                    left_tile_count: None,
                });
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri: _,
            } => {
                let tile = parse_mjai_tile(&pai);
                let is_liqi = builder.liqi_flags[actor];

                let is_wliqi = is_liqi && builder.first_discard[actor] && !builder.has_calls;
                if is_wliqi {
                    builder.wliqi_flags[actor] = true;
                }

                builder.actions.push(Action::DiscardTile {
                    seat: actor,
                    tile,
                    is_liqi,
                    is_wliqi,
                    doras: None,
                });

                builder.first_discard[actor] = false;
                if is_liqi {
                    builder.liqi_flags[actor] = false;
                }
            }
            MjaiEvent::Reach { actor } => {
                builder.liqi_flags[actor] = true;
                builder.reached[actor] = true;
            }
            MjaiEvent::ReachAccepted { actor } => {
                builder.reach_accepted[actor] = true;
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                builder.has_calls = true;
                let mut tiles = vec![parse_mjai_tile(&pai)];
                let mut froms = vec![target];
                for c in &consumed {
                    tiles.push(parse_mjai_tile(c));
                    froms.push(actor);
                }
                builder.actions.push(Action::ChiPengGang {
                    seat: actor,
                    meld_type: MeldType::Chi,
                    tiles,
                    froms,
                });
            }
            MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                builder.has_calls = true;
                let mut tiles = vec![parse_mjai_tile(&pai)];
                let mut froms = vec![target];
                for c in &consumed {
                    tiles.push(parse_mjai_tile(c));
                    froms.push(actor);
                }
                builder.actions.push(Action::ChiPengGang {
                    seat: actor,
                    meld_type: MeldType::Pon,
                    tiles,
                    froms,
                });
            }
            MjaiEvent::Kan {
                actor,
                target,
                pai,
                consumed,
            } => {
                builder.has_calls = true;
                // Daiminkan
                let mut tiles = vec![parse_mjai_tile(&pai)];
                let mut froms = vec![target];
                for c in &consumed {
                    tiles.push(parse_mjai_tile(c));
                    froms.push(actor);
                }
                builder.actions.push(Action::ChiPengGang {
                    seat: actor,
                    meld_type: MeldType::Daiminkan,
                    tiles,
                    froms,
                });
            }
            MjaiEvent::Ankan { actor, consumed } => {
                builder.has_calls = true;
                let tiles: Vec<u8> = consumed.iter().map(|s| parse_mjai_tile(s)).collect();
                builder.actions.push(Action::AnGangAddGang {
                    seat: actor,
                    meld_type: MeldType::Ankan,
                    tiles,
                    tile_raw_id: consumed.first().map_or(0, |s| parse_mjai_tile(s) / 4),
                    doras: None,
                });
            }
            MjaiEvent::Kakan { actor, pai } => {
                builder.has_calls = true;
                let tile = parse_mjai_tile(&pai);
                builder.actions.push(Action::AnGangAddGang {
                    seat: actor,
                    meld_type: MeldType::Kakan,
                    tiles: vec![tile],
                    tile_raw_id: 0,
                    doras: None,
                });
            }
            MjaiEvent::Dora { dora_marker } => {
                let marker = parse_mjai_tile(&dora_marker);
                builder.actions.push(Action::Dora {
                    dora_marker: marker,
                });
            }
            MjaiEvent::Hora {
                actor,
                target,
                pai,
                uradora_markers,
                yaku: _,
                fu,
                han,
                scores,
                delta,
            } => {
                let hu_tile_id = if let Some(p) = pai {
                    parse_mjai_tile(&p)
                } else {
                    // A kan dora reveal can intervene between the winning tile and hora.
                    let source = builder
                        .actions
                        .iter()
                        .rev()
                        .find(|a| !matches!(a, Action::Dora { .. }));
                    match source {
                        Some(Action::DealTile { tile, .. } | Action::DiscardTile { tile, .. }) => {
                            *tile
                        }
                        Some(Action::AnGangAddGang { tiles, .. }) => {
                            tiles.first().copied().unwrap_or(0)
                        }
                        Some(Action::BaBei { .. }) => parse_mjai_tile("N"),
                        _ => 0,
                    }
                };

                let mut hule_data = HuleData {
                    seat: actor,
                    hu_tile: hu_tile_id,
                    zimo: actor == target, // If actor is target, it's Tsumo
                    count: han.unwrap_or(0),
                    fu: fu.unwrap_or(0),
                    fans: Vec::new(),
                    li_doras: None,
                    yiman: false,
                    point_rong: 0,
                    point_zimo_qin: 0,
                    point_zimo_xian: 0,
                };

                if let Some(uras) = uradora_markers {
                    let ud: Vec<u8> = uras.iter().map(|s| parse_mjai_tile(s)).collect();
                    builder.ura_doras = ud.clone();
                    hule_data.li_doras = Some(ud);
                }

                // Update end_scores: accumulate deltas for double/triple ron
                if let Some(s) = scores {
                    builder.end_scores = s;
                } else if let Some(d) = delta {
                    let is_first_hora = builder.pending_hule.is_empty();
                    for (i, val) in d.iter().enumerate() {
                        if i < builder.end_scores.len() {
                            if is_first_hora {
                                // First hora: initialize from starting scores.
                                // Use reach_accepted (not reached) because riichi
                                // that was ronned on the declaration tile is never
                                // accepted and the 1000 deposit is not paid.
                                let riichi_cost = if builder.reach_accepted[i] { 1000 } else { 0 };
                                builder.end_scores[i] = builder.scores[i] + val - riichi_cost;
                            } else {
                                // Subsequent hora: add delta to existing end_scores
                                builder.end_scores[i] += val;
                            }
                        }
                    }
                }

                // Buffer the hora for batching (double/triple ron)
                builder.pending_hule.push(hule_data);
            }
            MjaiEvent::Kita { actor } => {
                builder.has_calls = true;
                builder.actions.push(Action::BaBei {
                    seat: actor,
                    moqie: false,
                    doras: None,
                });
            }
            MjaiEvent::Ryukyoku {
                actor,
                reason,
                tehais,
                delta,
                scores,
                ..
            } => {
                if let Some(s) = scores {
                    builder.end_scores = s;
                } else if let Some(d) = delta {
                    for (i, val) in d.iter().enumerate() {
                        if i < builder.end_scores.len() {
                            // A triple ron cancels riichi on the declaration discard.
                            let paid = if reason.as_deref() == Some("sanchaho") {
                                builder.reach_accepted[i]
                            } else {
                                builder.reached[i]
                            };
                            let riichi_cost = if paid { 1000 } else { 0 };
                            builder.end_scores[i] = builder.scores[i] + val - riichi_cost;
                        }
                    }
                }
                let draw_type = match reason.as_deref().map(canonical_draw_reason) {
                    Some(NINE_TERMINALS_DRAW) => Some(super::NINE_TERMINALS_LIUJU),
                    Some("sufuurenta") => Some(super::FOUR_WINDS_LIUJU),
                    Some(FOUR_KAN_DRAW) => Some(super::FOUR_KAN_LIUJU),
                    Some("suucha_riichi") => Some(super::FOUR_RIICHI_LIUJU),
                    Some("sanchaho") => Some(super::TRIPLE_RON_LIUJU),
                    _ => None,
                };
                let draw = if let Some(lj_type) = draw_type {
                    let (seat, tiles) = if lj_type == super::NINE_TERMINALS_LIUJU {
                        let seat = builder.nine_terminals_seat(actor)?;
                        let tiles = tehais
                            .as_ref()
                            .and_then(|hands| hands.get(seat))
                            .into_iter()
                            .flatten()
                            .filter_map(|t| mjai_to_tid(t))
                            .collect();
                        (seat, tiles)
                    } else {
                        (actor.unwrap_or(0), vec![])
                    };
                    Action::LiuJu {
                        lj_type,
                        seat,
                        tiles,
                    }
                } else {
                    Action::NoTile
                };
                builder.actions.push(draw);
            }
            _ => {}
        }
        Ok(())
    }
}

/*
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    // Test disabled due to linking issues in CI environment (missing python symbols).
    // To run locally, ensure binding env is set up.
    // #[test]
    fn test_mjai_parsing() {
        let json_data = r#"
{"type":"start_game"}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["1s","1s","1s","2s","3s","4s","5s","6s","7s","8s","9s","9s","9s"],["1s","1s","1s","2s","3s","4s","5s","6s","7s","8s","9s","9s","9s"],["1s","1s","1s","2s","3s","4s","5s","6s","7s","8s","9s","9s","9s"],["1s","1s","1s","2s","3s","4s","5s","6s","7s","8s","9s","9s","9s"]]}
{"type":"tsumo","actor":0,"pai":"2m"}
{"type":"dahai","actor":0,"pai":"2m","tsumogiri":false}
{"type":"ryukyoku","reason":"fanpai"}
{"type":"end_kyoku"}
{"type":"end_game"}
"#;
        let mut path = std::env::temp_dir();
        path.push("test_mjai.jsonl");
        let mut file = File::create(&path).unwrap();
        writeln!(file, "{}", json_data.trim()).unwrap();

        let path_str = path.to_str().unwrap().to_string();

        let replay = MjaiReplay::from_jsonl(path_str.clone()).expect("Failed to parse MJAI");
        assert_eq!(replay.rounds.len(), 1);
        let kyoku = &replay.rounds[0];
        assert_eq!(kyoku.actions.len(), 3);

        // ... (assertions)

        let _ = std::fs::remove_file(path);
    }
}
*/
