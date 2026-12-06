/*
 * replay/mod.rs: Utilities for replaying games to verify the agari calculator.
 */
#![allow(clippy::useless_conversion)]

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyDict, PyDictMethods, PyList, PyListMethods};
use std::sync::Arc;

#[cfg(feature = "python")]
use crate::action::Action as EnvAction;
#[cfg(feature = "python")]
use crate::action::Action3P;
#[cfg(feature = "python")]
use crate::action::ActionType;
#[cfg(feature = "python")]
use crate::hand_evaluator::HandEvaluator;
#[cfg(feature = "python")]
use crate::hand_evaluator_3p::HandEvaluator3P;
use crate::types::MeldType;
#[cfg(feature = "python")]
use crate::types::WinResult;
#[cfg(feature = "python")]
use crate::types::{Conditions, Meld};

pub mod mjai_replay;
pub mod mjsoul_replay;

pub use mjai_replay::MjaiEvent;
#[cfg(feature = "python")]
pub use mjai_replay::MjaiReplay;
#[cfg(feature = "python")]
pub use mjsoul_replay::MjSoulReplay;

#[derive(Clone, Debug)]
pub enum Action {
    DiscardTile {
        seat: usize,
        tile: u8,
        is_liqi: bool,
        is_wliqi: bool,
        doras: Option<Vec<u8>>,
    },
    DealTile {
        seat: usize,
        tile: u8,
        doras: Option<Vec<u8>>,
        left_tile_count: Option<u8>,
    },
    ChiPengGang {
        seat: usize,
        meld_type: MeldType,
        tiles: Vec<u8>,
        froms: Vec<usize>,
    },
    AnGangAddGang {
        seat: usize,
        meld_type: MeldType,
        tiles: Vec<u8>,
        tile_raw_id: u8,
        doras: Option<Vec<u8>>,
    },
    Dora {
        dora_marker: u8,
    },
    Hule {
        hules: Vec<HuleData>,
    },
    NoTile,
    BaBei {
        seat: usize,
        moqie: bool,
        doras: Option<Vec<u8>>,
    },
    LiuJu {
        lj_type: u8,
        seat: usize,
        tiles: Vec<u8>,
    },
    Other(String),
}

impl Action {
    /// Full list of dora indicators attached to this action, if any. MjSoul
    /// records attach it to the action on which a kan dora becomes visible.
    pub fn revealed_doras(&self) -> Option<&[u8]> {
        match self {
            Action::DiscardTile { doras, .. }
            | Action::DealTile { doras, .. }
            | Action::AnGangAddGang { doras, .. }
            | Action::BaBei { doras, .. } => doras.as_deref(),
            _ => None,
        }
    }
}

// Mahjong Soul RecordLiuJu codes shared by the native and MJAI readers.
#[cfg(feature = "python")]
const NINE_TERMINALS_LIUJU: u8 = 1;
#[cfg(feature = "python")]
const FOUR_WINDS_LIUJU: u8 = 2;
#[cfg(feature = "python")]
const FOUR_KAN_LIUJU: u8 = 3;
#[cfg(feature = "python")]
const FOUR_RIICHI_LIUJU: u8 = 4;
pub(crate) const TRIPLE_RON_LIUJU: u8 = 5;

pub(crate) fn validate_nine_terminals_seat(
    seat: Option<usize>,
    players: usize,
) -> Result<usize, String> {
    match seat {
        Some(s) if s < players => Ok(s),
        Some(s) => Err(format!(
            "Nine-terminals declaring seat {s} is out of range for a {players}-player game"
        )),
        None => Err("Nine-terminals draw requires a declaring seat or preceding draw".into()),
    }
}

#[cfg(feature = "python")]
fn nine_terminals_action(seat: usize, players: usize) -> PyResult<(u8, EnvAction)> {
    let pid = validate_nine_terminals_seat(Some(seat), players)
        .map_err(pyo3::exceptions::PyValueError::new_err)? as u8;
    Ok((
        pid,
        EnvAction::new(ActionType::KyushuKyuhai, None, vec![], Some(pid)),
    ))
}

#[cfg(feature = "python")]
fn next_response_action(following: &[Action]) -> Option<&Action> {
    following
        .iter()
        .find(|a| !matches!(a, Action::Dora { .. } | Action::Other(_)))
}

/// A replacement draw or a four-kan abort after kita confirms all passes. An unfinished log leaves the response unknown.
#[cfg(feature = "python")]
fn kan_response(
    following: &[Action],
    declarer: usize,
    kita_can_abort: bool,
) -> Option<&[HuleData]> {
    match next_response_action(following)? {
        Action::Hule { hules } => Some(hules),
        Action::DealTile { seat, .. } if *seat == declarer => Some(&[]),
        // Tenhou sanma can end with kita directly followed by four-kan abort.
        Action::LiuJu {
            lj_type: FOUR_KAN_LIUJU,
            ..
        } if kita_can_abort => Some(&[]),
        _ => None,
    }
}

/// The discard that the action at `idx` responds to, if it directly follows one.
#[cfg(feature = "python")]
fn discard_before(actions: &[Action], idx: usize) -> Option<(u8, u8)> {
    match actions[..idx]
        .iter()
        .rev()
        .find(|a| !matches!(a, Action::Dora { .. } | Action::Other(_)))?
    {
        Action::DiscardTile { seat, tile, .. } => Some((*seat as u8, *tile)),
        _ => None,
    }
}

#[cfg(feature = "python")]
fn logged_call(seat: usize, meld: MeldType, tiles: &[u8], froms: &[usize]) -> EnvAction {
    let action_type = match meld {
        MeldType::Pon => ActionType::Pon,
        MeldType::Daiminkan => ActionType::Daiminkan,
        _ => ActionType::Chi,
    };
    let called = froms.iter().position(|&from| from != seat).unwrap_or(0);
    let mut consumed = tiles.to_vec();
    let tile = (called < consumed.len()).then(|| consumed.remove(called));
    EnvAction::new(action_type, tile, consumed, Some(seat as u8))
}

#[cfg(feature = "python")]
fn logged_win(
    seat: u8,
    is_tsumo: bool,
    drawn_tile: Option<u8>,
    last_discard: Option<(u8, u8)>,
) -> EnvAction {
    if is_tsumo {
        return EnvAction::new(ActionType::Tsumo, drawn_tile, vec![], Some(seat)).with_target(seat);
    }
    let mut ron = EnvAction::new(
        ActionType::Ron,
        last_discard.map(|(_, tile)| tile),
        vec![],
        Some(seat),
    );
    ron.target = last_discard.map(|(declarer, _)| declarer);
    ron
}

/// Actions store consumed tiles in sorted order. Logs distinguish red fives
/// but cannot identify the physical copy of an ordinary tile.
#[cfg(feature = "python")]
fn is_taken_claim(candidate: &EnvAction, taken: &EnvAction) -> bool {
    let kind = |t: u8| (t / 4, matches!(t, 16 | 52 | 88));
    candidate.action_type == taken.action_type
        && candidate.tile.map(kind) == taken.tile.map(kind)
        && candidate.consume_tiles.iter().copied().map(kind).eq(taken
            .consume_tiles
            .iter()
            .copied()
            .map(kind))
}

#[derive(Clone, Debug)]
pub struct HuleData {
    pub seat: usize,
    pub hu_tile: u8,
    pub zimo: bool,
    pub count: u32,
    pub fu: u32,
    pub fans: Vec<u32>,
    pub li_doras: Option<Vec<u8>>,
    pub yiman: bool,
    pub point_rong: u32,
    pub point_zimo_qin: u32,
    pub point_zimo_xian: u32,
}

#[cfg(feature = "python")]
#[pyclass(module = "riichienv._riichienv")]
pub struct KyokuStepIterator {
    state: crate::state::GameState,
    actions: Arc<[Action]>,
    idx: usize,
    pending_action: Option<(u8, EnvAction)>,
    filter_seat: Option<u8>,
    skip_single_action: bool,
    /// Queued (pid, observation) pairs for players who implicitly passed
    /// on a claim opportunity (pon/chi/ron) that existed in the log.
    pending_pass_obs: Vec<(u8, crate::observation::Observation)>,
    /// Observations of the players who ron an ankan, taken before the ankan
    /// is applied, as in live play.
    pending_ron_obs: Vec<(u8, crate::observation::Observation)>,
    /// Queued ron decisions in reverse order, including all three claims
    /// when the hand ends in a triple-ron draw.
    pending_ron_steps: Vec<(u8, crate::observation::Observation, EnvAction)>,
    /// Dora reveals logged before the discard that reveals them.
    deferred_doras: Vec<u8>,
}

#[cfg(feature = "python")]
#[pyclass(module = "riichienv._riichienv")]
pub struct KyokuStepIterator3P {
    state: crate::state_3p::GameState3P,
    actions: Arc<[Action]>,
    idx: usize,
    pending_action: Option<(u8, EnvAction)>,
    filter_seat: Option<u8>,
    skip_single_action: bool,
    /// Queued (pid, observation) pairs for players who implicitly passed
    /// on a claim opportunity (pon/ron) that existed in the log.
    pending_pass_obs: Vec<(u8, crate::observation_3p::Observation3P)>,
    /// Observations of the players who ron an ankan, taken before the ankan
    /// is applied, as in live play.
    pending_ron_obs: Vec<(u8, crate::observation_3p::Observation3P)>,
    /// RON steps of the second and later winners of a multiple ron, in
    /// reverse order.
    pending_ron_steps: Vec<(u8, crate::observation_3p::Observation3P, EnvAction)>,
    /// Dora reveals logged before the discard that reveals them.
    deferred_doras: Vec<u8>,
}

#[cfg(feature = "python")]
impl KyokuStepIterator {
    /// A triple-ron draw records all three responses in a single LiuJu.
    /// Capture each decision while the discard or robbable kan is still visible.
    fn _queue_triple_ron(
        &mut self,
        declarer: u8,
        tile: u8,
        draw: &Action,
    ) -> crate::errors::RiichiResult<()> {
        let mut steps = Vec::with_capacity(3);
        for distance in (1..4).rev() {
            let seat = (declarer + distance) % 4;
            let mut ron = logged_win(seat, false, None, Some((declarer, tile)));
            // A closed kan can be robbed before it is applied to the state.
            let saved = self.state.last_discard.replace((declarer, tile));
            let obs = self._claim_observation(seat, &mut ron, draw);
            self.state.last_discard = saved;
            steps.push((seat, obs?, ron));
        }
        self.pending_ron_steps = steps;
        Ok(())
    }

    /// A discard can be followed by explicit claims, implicit passes, or a
    /// single draw event recording all three ron claims.
    fn _collect_discard_responses(
        &mut self,
        discarder: u8,
        tile: u8,
        following: &[Action],
    ) -> crate::errors::RiichiResult<()> {
        use crate::state::legal_actions::GameStateLegalActions;
        let claimers: Vec<u8> = match next_response_action(following) {
            Some(
                draw @ Action::LiuJu {
                    lj_type: TRIPLE_RON_LIUJU,
                    ..
                },
            ) => {
                return self._queue_triple_ron(discarder, tile, draw);
            }
            Some(Action::ChiPengGang { seat, .. }) => vec![*seat as u8],
            Some(Action::Hule { hules }) => hules
                .iter()
                .filter(|h| !h.zimo)
                .map(|h| h.seat as u8)
                .collect(),
            _ => Vec::new(),
        };
        let np = self.state.players.len() as u8;

        for i in 0..np {
            if i == discarder {
                continue;
            }
            let (claim_actions, missed) =
                self.state._get_claim_actions_for_player(i, discarder, tile);
            // A completed shape without a yaku causes temporary furiten even
            // though Ron is not offered, as in live play.
            if missed {
                self.state.players[i as usize].missed_agari_doujun = true;
            }
            if claimers.contains(&i) {
                continue;
            }
            if claim_actions.is_empty() {
                continue;
            }

            let had_ron = claim_actions
                .iter()
                .any(|a| a.action_type == ActionType::Ron);

            // Temporarily set up WaitResponse state to get a proper observation.
            let orig_phase = self.state.phase;
            let orig_active = self.state.active_players.clone();
            let orig_claims = self.state.current_claims.clone();

            self.state.phase = crate::action::Phase::WaitResponse;
            self.state.active_players = vec![i];
            self.state.current_claims.clear();
            self.state.current_claims.insert(i, claim_actions);

            let obs = self.state.get_observation(i);

            self.state.phase = orig_phase;
            self.state.active_players = orig_active;
            self.state.current_claims = orig_claims;

            self.pending_pass_obs.push((i, obs));

            // Apply furiten: passing on a ron opportunity triggers same-turn furiten.
            if had_ron {
                let iu = i as usize;
                self.state.players[iu].missed_agari_doujun = true;
                if self.state.players[iu].riichi_declared {
                    self.state.players[iu].missed_agari_riichi = true;
                }
            }
        }
        Ok(())
    }

    /// Observation for a call or ron taken in the log. When it responds to
    /// a discard, the other claims the player could have made are offered
    /// too, as in live play.
    fn _claim_observation(
        &mut self,
        pid: u8,
        env_action: &mut EnvAction,
        log_action: &Action,
    ) -> crate::errors::RiichiResult<crate::observation::Observation> {
        use crate::state::legal_actions::GameStateLegalActions;
        let saved_claims = self.state.current_claims.clone();
        if let Some((discarder, tile)) = discard_before(&self.actions, self.idx)
            && discarder != pid
        {
            let (claims, _) = self
                .state
                ._get_claim_actions_for_player(pid, discarder, tile);
            if let Some(taken) = claims.iter().find(|c| is_taken_claim(c, env_action)) {
                *env_action = taken.clone();
            }
            self.state.current_claims.insert(pid, claims);
        }
        let obs =
            self.state
                .get_observation_for_replay(pid, env_action, &format!("{:?}", log_action));
        self.state.current_claims = saved_claims;
        obs
    }

    /// Capture responses to a robbable kan, including furiten for a missed ron.
    ///
    /// Live play opens the window before an ankan is applied, so only for
    /// ankan the winner's observation is also saved here (`keep_winner_obs`).
    fn _collect_kan_responses(
        &mut self,
        declarer: u8,
        tile: u8,
        ronners: &[u8],
        following: &[Action],
        keep_winner_obs: bool,
    ) -> crate::errors::RiichiResult<()> {
        if let Some(
            draw @ Action::LiuJu {
                lj_type: TRIPLE_RON_LIUJU,
                ..
            },
        ) = next_response_action(following)
        {
            return self._queue_triple_ron(declarer, tile, draw);
        }
        let Some(winners) = kan_response(following, declarer as usize, false) else {
            return Ok(());
        };

        for &i in ronners {
            let is_winner = winners.iter().any(|h| h.seat == i as usize);
            if is_winner && !keep_winner_obs {
                continue;
            }

            let orig_phase = self.state.phase;
            let orig_active = self.state.active_players.clone();
            let orig_claims = self.state.current_claims.clone();
            let orig_last_discard = self.state.last_discard;

            self.state.phase = crate::action::Phase::WaitResponse;
            self.state.active_players = vec![i];
            self.state.current_claims.clear();
            self.state.current_claims.insert(
                i,
                vec![
                    EnvAction::new(ActionType::Ron, Some(tile), vec![], Some(i))
                        .with_target(declarer),
                ],
            );
            self.state.last_discard = Some((declarer, tile));

            let obs = self.state.get_observation(i);

            self.state.phase = orig_phase;
            self.state.active_players = orig_active;
            self.state.current_claims = orig_claims;
            self.state.last_discard = orig_last_discard;

            if is_winner {
                self.pending_ron_obs.push((i, obs));
                continue;
            }
            self.pending_pass_obs.push((i, obs));

            let iu = i as usize;
            self.state.players[iu].missed_agari_doujun = true;
            if self.state.players[iu].riichi_declared {
                self.state.players[iu].missed_agari_riichi = true;
            }
        }
        Ok(())
    }

    /// Apply consecutive explicit dora reveals at the current log position.
    fn _apply_following_doras(&mut self) {
        while let Some(action @ Action::Dora { .. }) = self.actions.get(self.idx) {
            self.state.apply_log_action(action);
            self.idx += 1;
        }
    }

    /// Apply the kan doras that a discard reveals: the discarder decides
    /// without them, the responders see them. Logs put the reveal either
    /// right before the discard (live play) or right after it.
    fn _apply_doras_revealed_by_discard(&mut self) {
        for dora_marker in std::mem::take(&mut self.deferred_doras) {
            self.state.apply_log_action(&Action::Dora { dora_marker });
        }
        self._apply_following_doras();
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl KyokuStepIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let actions = slf.actions.clone();

        loop {
            // Drain queued pass observations first
            if let Some((pid, obs)) = slf.pending_pass_obs.pop() {
                let pass_action = EnvAction::new(ActionType::Pass, None, vec![], Some(pid));

                if let Some(target) = slf.filter_seat {
                    if pid == target {
                        if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                            continue;
                        }
                        let py = slf.py();
                        return Ok(Some((obs, pass_action).into_pyobject(py)?.unbind().into()));
                    }
                    continue;
                } else {
                    let py = slf.py();
                    return Ok(Some(
                        (pid, obs, pass_action).into_pyobject(py)?.unbind().into(),
                    ));
                }
            }

            if let Some((pid, action)) = slf.pending_action.take() {
                let mut staged_riichi = false;
                if action.action_type == crate::action::ActionType::Discard {
                    let p = &mut slf.state.players[pid as usize];
                    if !p.riichi_declared && !p.riichi_stage {
                        // Replay reach+dahai as two decisions. For the second
                        // (discard) decision, legal actions must reflect that
                        // reach has already been declared.
                        p.riichi_stage = true;
                        staged_riichi = true;
                    }
                }
                let obs_result =
                    slf.state
                        .get_observation_for_replay(pid, &action, &format!("{:?}", action));
                if staged_riichi {
                    slf.state.players[pid as usize].riichi_stage = false;
                }
                let obs = obs_result?;

                let discard_tile_for_pass = action.tile;
                let discarder_for_pass = pid;

                let current_log_action = &actions[slf.idx];
                slf.state.apply_log_action(current_log_action);
                slf.idx += 1;
                if action.action_type == ActionType::Discard {
                    slf._apply_doras_revealed_by_discard();
                }

                // Collect pass observations for discards (including riichi discards)
                if action.action_type == ActionType::Discard
                    && let Some(dtile) = discard_tile_for_pass
                {
                    let following = &actions[slf.idx..];
                    slf._collect_discard_responses(discarder_for_pass, dtile, following)?;
                }

                if let Some(target) = slf.filter_seat {
                    if pid == target {
                        // Filter forced actions if requested
                        if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                            continue;
                        }

                        let py = slf.py();
                        return Ok(Some((obs, action).into_pyobject(py)?.unbind().into()));
                    }
                    continue;
                } else {
                    let py = slf.py();
                    return Ok(Some((pid, obs, action).into_pyobject(py)?.unbind().into()));
                }
            }

            // Then the remaining winners of a multiple ron
            if let Some((pid, obs, ron_action)) = slf.pending_ron_steps.pop() {
                if let Some(target) = slf.filter_seat {
                    if pid == target {
                        if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                            continue;
                        }
                        let py = slf.py();
                        return Ok(Some((obs, ron_action).into_pyobject(py)?.unbind().into()));
                    }
                    continue;
                } else {
                    let py = slf.py();
                    return Ok(Some(
                        (pid, obs, ron_action).into_pyobject(py)?.unbind().into(),
                    ));
                }
            }

            if slf.idx >= actions.len() {
                return Ok(None);
            }

            let action = &actions[slf.idx];
            match action {
                Action::LiuJu {
                    lj_type: NINE_TERMINALS_LIUJU,
                    seat,
                    ..
                } => {
                    slf.pending_action =
                        Some(nine_terminals_action(*seat, slf.state.players.len())?);
                }
                Action::DealTile { .. }
                | Action::BaBei { .. }
                | Action::NoTile
                | Action::LiuJu { .. } => {
                    slf.state.apply_log_action(action);
                    slf.idx += 1;
                }
                Action::Dora { dora_marker } => {
                    // A reveal logged right before a discard takes effect
                    // with that discard.
                    let next = actions[slf.idx..]
                        .iter()
                        .find(|a| !matches!(a, Action::Dora { .. } | Action::Other(_)));
                    if matches!(next, Some(Action::DiscardTile { .. })) {
                        slf.deferred_doras.push(*dora_marker);
                    } else {
                        slf.state.apply_log_action(action);
                    }
                    slf.idx += 1;
                }
                Action::Other(_) => {
                    slf.idx += 1;
                }
                Action::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    ..
                } => {
                    let pid = *seat as u8;
                    let env_action = EnvAction::new(
                        crate::action::ActionType::Discard,
                        Some(*tile),
                        Vec::new(),
                        None,
                    );

                    if *is_liqi {
                        let riichi_action = EnvAction::new(
                            crate::action::ActionType::Riichi,
                            None,
                            Vec::new(),
                            None,
                        );

                        let obs = slf.state.get_observation_for_replay(
                            pid,
                            &riichi_action,
                            &format!("{:?}", action),
                        )?;

                        slf.pending_action = Some((pid, env_action));

                        if let Some(target) = slf.filter_seat {
                            if pid == target {
                                let py = slf.py();
                                return Ok(Some(
                                    (obs, riichi_action).into_pyobject(py)?.unbind().into(),
                                ));
                            }
                        } else {
                            let py = slf.py();
                            return Ok(Some(
                                (pid, obs, riichi_action).into_pyobject(py)?.unbind().into(),
                            ));
                        }
                    } else {
                        let discard_tile = *tile;
                        let obs = slf.state.get_observation_for_replay(
                            pid,
                            &env_action,
                            &format!("{:?}", action),
                        )?;

                        slf.state.apply_log_action(action);
                        slf.idx += 1;
                        slf._apply_doras_revealed_by_discard();

                        // Collect pass observations for players who could
                        // have claimed this discard but didn't.
                        let following = &actions[slf.idx..];
                        slf._collect_discard_responses(pid, discard_tile, following)?;

                        if let Some(target) = slf.filter_seat {
                            if pid == target {
                                if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                    continue;
                                }

                                let py = slf.py();
                                return Ok(Some(
                                    (obs, env_action).into_pyobject(py)?.unbind().into(),
                                ));
                            }
                        } else {
                            let py = slf.py();
                            return Ok(Some(
                                (pid, obs, env_action).into_pyobject(py)?.unbind().into(),
                            ));
                        }
                    }
                }
                Action::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    froms,
                } => {
                    let pid = *seat as u8;
                    let mut env_action = logged_call(*seat, *meld_type, tiles, froms);
                    let obs = slf._claim_observation(pid, &mut env_action, action)?;

                    slf.state.apply_log_action(action);
                    slf.idx += 1;

                    if let Some(target) = slf.filter_seat {
                        if pid == target {
                            if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                continue;
                            }
                            let py = slf.py();
                            return Ok(Some((obs, env_action).into_pyobject(py)?.unbind().into()));
                        }
                    } else {
                        let py = slf.py();
                        return Ok(Some(
                            (pid, obs, env_action).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                }
                Action::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    ..
                } => {
                    let pid = *seat as u8;
                    let atype = match meld_type {
                        MeldType::Ankan => crate::action::ActionType::Ankan,
                        MeldType::Kakan => crate::action::ActionType::Kakan,
                        _ => crate::action::ActionType::Ankan,
                    };

                    let env_action = match atype {
                        crate::action::ActionType::Ankan => {
                            let t34 = tiles[0] / 4;
                            let lowest = t34 * 4;
                            let consume = vec![lowest, lowest + 1, lowest + 2, lowest + 3];
                            EnvAction::new(atype, Some(lowest), consume, None)
                        }
                        crate::action::ActionType::Kakan => {
                            let t34 = tiles[0] / 4;
                            let tile = tiles[0];
                            // Find the existing Pon meld to get its tiles
                            let mut consume = Vec::new();
                            for m in &slf.state.players[pid as usize].melds {
                                if m.meld_type == MeldType::Pon && m.tiles[0] / 4 == t34 {
                                    consume = m.tiles.clone();
                                    break;
                                }
                            }
                            EnvAction::new(atype, Some(tile), consume, None)
                        }
                        _ => {
                            let tile = tiles.first().copied();
                            EnvAction::new(atype, tile, tiles.to_vec(), None)
                        }
                    };

                    let obs = slf.state.get_observation_for_replay(
                        pid,
                        &env_action,
                        &format!("{:?}", action),
                    )?;

                    // Collect pass observations for players who could have
                    // ronned this kan (chankan / kokushi on ankan) but didn't.
                    // Live play opens the window before an ankan is applied,
                    // but after a kakan is applied.
                    let is_ankan = atype == crate::action::ActionType::Ankan;
                    if is_ankan && let Some(ron_tile) = env_action.tile {
                        let ronners = slf.state._kan_ron_candidates(pid, ron_tile, true);
                        let following = &actions[slf.idx + 1..];
                        slf._collect_kan_responses(pid, ron_tile, &ronners, following, true)?;
                    }

                    slf.state.apply_log_action(action);
                    slf.idx += 1;

                    if !is_ankan && let Some(ron_tile) = env_action.tile {
                        if !slf.state.rule.chankan_precedes_pending_kan_dora {
                            slf._apply_following_doras();
                        }
                        let ronners = slf.state._kan_ron_candidates(pid, ron_tile, false);
                        let following = &actions[slf.idx..];
                        slf._collect_kan_responses(pid, ron_tile, &ronners, following, false)?;
                    }

                    if let Some(target) = slf.filter_seat {
                        if pid == target {
                            if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                continue;
                            }
                            let py = slf.py();
                            return Ok(Some((obs, env_action).into_pyobject(py)?.unbind().into()));
                        }
                    } else {
                        let py = slf.py();
                        return Ok(Some(
                            (pid, obs, env_action).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                }
                Action::Hule { hules } => {
                    // One step per winner; every winner decides on the state
                    // before the win is applied.
                    let mut stashed = std::mem::take(&mut slf.pending_ron_obs);
                    let mut steps = Vec::with_capacity(hules.len());
                    for hule in hules {
                        let pid = hule.seat as u8;
                        // A win by anyone but the player in turn is a ron.
                        let is_tsumo = hule.zimo && pid == slf.state.current_player;
                        let mut env_action =
                            logged_win(pid, is_tsumo, slf.state.drawn_tile, slf.state.last_discard);
                        let obs = match stashed.iter().position(|(seat, _)| *seat == pid) {
                            Some(i) => stashed.swap_remove(i).1,
                            None => slf._claim_observation(pid, &mut env_action, action)?,
                        };
                        steps.push((pid, obs, env_action));
                    }

                    slf.state.apply_log_action(action);
                    slf.idx += 1;

                    steps.reverse();
                    let Some((pid, obs, env_action)) = steps.pop() else {
                        continue;
                    };
                    slf.pending_ron_steps = steps;

                    if let Some(target) = slf.filter_seat {
                        if pid == target {
                            if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                continue;
                            }
                            let py = slf.py();
                            return Ok(Some((obs, env_action).into_pyobject(py)?.unbind().into()));
                        }
                    } else {
                        let py = slf.py();
                        return Ok(Some(
                            (pid, obs, env_action).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                }
            }
        }
    }
}

#[cfg(feature = "python")]
impl KyokuStepIterator3P {
    /// After a discard is applied, check which other players could have
    /// claimed (pon/ron) but didn't. For each such player, generate a
    /// pass observation so that "none" actions appear in the training data.
    ///
    /// `discarder`: the player who discarded
    /// `tile`: the discarded tile (136-encoding)
    /// `claimers`: seats of players who actually claimed (from peek).
    ///             Others with claim options implicitly passed.
    fn _collect_pass_observations(&mut self, discarder: u8, tile: u8, claimers: &[u8]) {
        use crate::state_3p::legal_actions::GameState3PLegalActions;
        let np = self.state.players.len() as u8;

        for i in 0..np {
            if i == discarder {
                continue;
            }
            let (claim_actions, missed) =
                self.state._get_claim_actions_for_player(i, discarder, tile);
            // A completed shape without a yaku causes temporary furiten even
            // though Ron is not offered, as in live play.
            if missed {
                self.state.players[i as usize].missed_agari_doujun = true;
            }
            if claimers.contains(&i) {
                continue;
            }
            if claim_actions.is_empty() {
                continue;
            }

            let had_ron = claim_actions
                .iter()
                .any(|a| a.action_type == ActionType::Ron);

            // This player could have claimed but passed.
            // Temporarily set up WaitResponse state to get a proper observation.
            let orig_phase = self.state.phase;
            let orig_active = self.state.active_players.clone();
            let orig_claims = self.state.current_claims.clone();

            self.state.phase = crate::action::Phase::WaitResponse;
            self.state.active_players = vec![i];
            self.state.current_claims.clear();
            self.state.current_claims.insert(i, claim_actions);

            let obs = self.state.get_observation(i);

            // Restore state
            self.state.phase = orig_phase;
            self.state.active_players = orig_active;
            self.state.current_claims = orig_claims;

            self.pending_pass_obs.push((i, obs));

            // Apply furiten: passing on a ron opportunity triggers same-turn furiten.
            if had_ron {
                let iu = i as usize;
                self.state.players[iu].missed_agari_doujun = true;
                if self.state.players[iu].riichi_declared {
                    self.state.players[iu].missed_agari_riichi = true;
                }
            }
        }
    }

    /// Observation for a call or ron taken in the log. When it responds to
    /// a discard, the other claims the player could have made are offered
    /// too, as in live play.
    fn _claim_observation(
        &mut self,
        pid: u8,
        env_action: &mut EnvAction,
        log_action: &Action,
    ) -> crate::errors::RiichiResult<crate::observation_3p::Observation3P> {
        use crate::state_3p::legal_actions::GameState3PLegalActions;
        let saved_claims = self.state.current_claims.clone();
        if let Some((discarder, tile)) = discard_before(&self.actions, self.idx)
            && discarder != pid
        {
            let (claims, _) = self
                .state
                ._get_claim_actions_for_player(pid, discarder, tile);
            if let Some(taken) = claims.iter().find(|c| is_taken_claim(c, env_action)) {
                *env_action = taken.clone();
            }
            self.state.current_claims.insert(pid, claims);
        }
        let obs =
            self.state
                .get_observation_for_replay(pid, env_action, &format!("{:?}", log_action));
        self.state.current_claims = saved_claims;
        obs
    }

    /// Peek at the next log action to determine if someone claimed.
    /// Returns all claimer seats (handles double ron).
    fn _peek_next_claimers(&self) -> Vec<u8> {
        if self.idx >= self.actions.len() {
            return Vec::new();
        }
        match &self.actions[self.idx] {
            Action::ChiPengGang { seat, .. } => vec![*seat as u8],
            Action::Hule { hules } => hules
                .iter()
                .filter(|h| !h.zimo)
                .map(|h| h.seat as u8)
                .collect(),
            _ => Vec::new(),
        }
    }
    /// Queue a pass observation for every player who could have ronned a kan
    /// (or kita) declaration but didn't, and set the furiten that passing on
    /// a win causes. `next_idx` is the first log action after the declaration.
    ///
    /// Live play opens the window before an ankan is applied, so only for
    /// ankan the winner's observation is also saved here.
    fn _collect_kan_pass_observations(
        &mut self,
        declarer: u8,
        tile: u8,
        ronners: &[u8],
        next_idx: usize,
        declaration: ActionType,
    ) {
        let kita_can_abort = declaration == ActionType::Kita
            && self
                .state
                .kita_can_abort(self.state.wall.dora_indicators.len() == 5);
        let Some(winners) =
            kan_response(&self.actions[next_idx..], declarer as usize, kita_can_abort)
        else {
            return;
        };

        for &i in ronners {
            let is_winner = winners.iter().any(|h| h.seat == i as usize);
            if is_winner && declaration != ActionType::Ankan {
                continue;
            }

            let orig_phase = self.state.phase;
            let orig_active = self.state.active_players.clone();
            let orig_claims = self.state.current_claims.clone();
            let orig_last_discard = self.state.last_discard;

            self.state.phase = crate::action::Phase::WaitResponse;
            self.state.active_players = vec![i];
            self.state.current_claims.clear();
            self.state.current_claims.insert(
                i,
                vec![
                    EnvAction::new(ActionType::Ron, Some(tile), vec![], Some(i))
                        .with_target(declarer),
                ],
            );
            self.state.last_discard = Some((declarer, tile));

            let obs = self.state.get_observation(i);

            self.state.phase = orig_phase;
            self.state.active_players = orig_active;
            self.state.current_claims = orig_claims;
            self.state.last_discard = orig_last_discard;

            if is_winner {
                self.pending_ron_obs.push((i, obs));
                continue;
            }
            self.pending_pass_obs.push((i, obs));

            let iu = i as usize;
            self.state.players[iu].missed_agari_doujun = true;
            if self.state.players[iu].riichi_declared {
                self.state.players[iu].missed_agari_riichi = true;
            }
        }
    }

    /// Apply consecutive explicit dora reveals at the current log position.
    fn _apply_following_doras(&mut self) {
        while let Some(action @ Action::Dora { .. }) = self.actions.get(self.idx) {
            self.state.apply_log_action(action);
            self.idx += 1;
        }
    }

    /// Apply the kan doras that a discard reveals: the discarder decides
    /// without them, the responders see them. Logs put the reveal either
    /// right before the discard (live play) or right after it.
    fn _apply_doras_revealed_by_discard(&mut self) {
        for dora_marker in std::mem::take(&mut self.deferred_doras) {
            self.state.apply_log_action(&Action::Dora { dora_marker });
        }
        self._apply_following_doras();
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl KyokuStepIterator3P {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let actions = slf.actions.clone();

        loop {
            // Drain queued pass observations first
            if let Some((pid, obs)) = slf.pending_pass_obs.pop() {
                let pass_action = EnvAction::new(ActionType::Pass, None, vec![], Some(pid));
                let pass_action_3p = Action3P::from_action(pass_action);

                if let Some(target) = slf.filter_seat {
                    if pid == target {
                        if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                            continue;
                        }
                        let py = slf.py();
                        return Ok(Some(
                            (obs, pass_action_3p).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                    continue;
                } else {
                    let py = slf.py();
                    return Ok(Some(
                        (pid, obs, pass_action_3p)
                            .into_pyobject(py)?
                            .unbind()
                            .into(),
                    ));
                }
            }

            if let Some((pid, action)) = slf.pending_action.take() {
                let mut staged_riichi = false;
                if action.action_type == crate::action::ActionType::Discard {
                    let p = &mut slf.state.players[pid as usize];
                    if !p.riichi_declared && !p.riichi_stage {
                        // Replay reach+dahai as two decisions. For the second
                        // (discard) decision, legal actions must reflect that
                        // reach has already been declared.
                        p.riichi_stage = true;
                        staged_riichi = true;
                    }
                }
                let obs_result =
                    slf.state
                        .get_observation_for_replay(pid, &action, &format!("{:?}", action));
                if staged_riichi {
                    slf.state.players[pid as usize].riichi_stage = false;
                }
                let obs = obs_result?;

                let discard_tile_for_pass = action.tile;
                let discarder_for_pass = pid;

                let current_log_action = &actions[slf.idx];
                slf.state.apply_log_action(current_log_action);
                slf.idx += 1;
                if action.action_type == ActionType::Discard {
                    slf._apply_doras_revealed_by_discard();
                }

                // Collect pass observations for discards (including riichi discards)
                if action.action_type == ActionType::Discard
                    && let Some(dtile) = discard_tile_for_pass
                {
                    let claimers = slf._peek_next_claimers();
                    slf._collect_pass_observations(discarder_for_pass, dtile, &claimers);
                }

                let action_3p = Action3P::from_action(action);

                if let Some(target) = slf.filter_seat {
                    if pid == target {
                        if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                            continue;
                        }

                        let py = slf.py();
                        return Ok(Some((obs, action_3p).into_pyobject(py)?.unbind().into()));
                    }
                    continue;
                } else {
                    let py = slf.py();
                    return Ok(Some(
                        (pid, obs, action_3p).into_pyobject(py)?.unbind().into(),
                    ));
                }
            }

            // Then the remaining winners of a multiple ron
            if let Some((pid, obs, ron_action)) = slf.pending_ron_steps.pop() {
                let ron_action = Action3P::from_action(ron_action);
                if let Some(target) = slf.filter_seat {
                    if pid == target {
                        if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                            continue;
                        }
                        let py = slf.py();
                        return Ok(Some((obs, ron_action).into_pyobject(py)?.unbind().into()));
                    }
                    continue;
                } else {
                    let py = slf.py();
                    return Ok(Some(
                        (pid, obs, ron_action).into_pyobject(py)?.unbind().into(),
                    ));
                }
            }

            if slf.idx >= actions.len() {
                return Ok(None);
            }

            let action = &actions[slf.idx];
            match action {
                Action::LiuJu {
                    lj_type: NINE_TERMINALS_LIUJU,
                    seat,
                    ..
                } => {
                    slf.pending_action =
                        Some(nine_terminals_action(*seat, slf.state.players.len())?);
                }
                Action::DealTile { .. } | Action::NoTile | Action::LiuJu { .. } => {
                    slf.state.apply_log_action(action);
                    slf.idx += 1;
                }
                Action::Dora { dora_marker } => {
                    // A reveal logged right before a discard takes effect
                    // with that discard.
                    let next = actions[slf.idx..]
                        .iter()
                        .find(|a| !matches!(a, Action::Dora { .. } | Action::Other(_)));
                    if matches!(next, Some(Action::DiscardTile { .. })) {
                        slf.deferred_doras.push(*dora_marker);
                    } else {
                        slf.state.apply_log_action(action);
                    }
                    slf.idx += 1;
                }
                Action::Other(_) => {
                    slf.idx += 1;
                }
                Action::BaBei { seat, .. } => {
                    let pid = *seat as u8;
                    let env_action =
                        EnvAction::new(crate::action::ActionType::Kita, None, Vec::new(), None);

                    let obs = slf.state.get_observation_for_replay(
                        pid,
                        &env_action,
                        &format!("{:?}", action),
                    )?;

                    slf.state.apply_log_action(action);
                    slf.idx += 1;
                    // Collect pass observations for players who could have
                    // ronned this kita but didn't.
                    if let Some((_, kita_tile)) = slf.state.last_discard {
                        if !slf.state.rule.kita_ron_precedes_pending_kan_dora {
                            slf._apply_following_doras();
                        }
                        let (ronners, shape_only) = slf.state._kita_ron_candidates(pid, kita_tile);
                        let next_idx = slf.idx;
                        slf._collect_kan_pass_observations(
                            pid,
                            kita_tile,
                            &ronners,
                            next_idx,
                            ActionType::Kita,
                        );
                        // A completed shape without a yaku still causes
                        // temporary furiten, as in live play.
                        for &i in &shape_only {
                            slf.state.players[i as usize].missed_agari_doujun = true;
                        }
                    }

                    let env_action_3p = Action3P::from_action(env_action);
                    if let Some(target) = slf.filter_seat {
                        if pid == target {
                            if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                continue;
                            }
                            let py = slf.py();
                            return Ok(Some(
                                (obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                            ));
                        }
                    } else {
                        let py = slf.py();
                        return Ok(Some(
                            (pid, obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                }
                Action::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    ..
                } => {
                    let pid = *seat as u8;
                    let env_action = EnvAction::new(
                        crate::action::ActionType::Discard,
                        Some(*tile),
                        Vec::new(),
                        None,
                    );

                    if *is_liqi {
                        let riichi_action = EnvAction::new(
                            crate::action::ActionType::Riichi,
                            None,
                            Vec::new(),
                            None,
                        );

                        let obs = slf.state.get_observation_for_replay(
                            pid,
                            &riichi_action,
                            &format!("{:?}", action),
                        )?;

                        slf.pending_action = Some((pid, env_action));

                        let riichi_action_3p = Action3P::from_action(riichi_action);
                        if let Some(target) = slf.filter_seat {
                            if pid == target {
                                let py = slf.py();
                                return Ok(Some(
                                    (obs, riichi_action_3p).into_pyobject(py)?.unbind().into(),
                                ));
                            }
                        } else {
                            let py = slf.py();
                            return Ok(Some(
                                (pid, obs, riichi_action_3p)
                                    .into_pyobject(py)?
                                    .unbind()
                                    .into(),
                            ));
                        }
                    } else {
                        let discard_tile = *tile;
                        let obs = slf.state.get_observation_for_replay(
                            pid,
                            &env_action,
                            &format!("{:?}", action),
                        )?;

                        slf.state.apply_log_action(action);
                        slf.idx += 1;
                        slf._apply_doras_revealed_by_discard();

                        // Collect pass observations for players who could
                        // have claimed this discard but didn't.
                        let claimers = slf._peek_next_claimers();
                        slf._collect_pass_observations(pid, discard_tile, &claimers);

                        let env_action_3p = Action3P::from_action(env_action);
                        if let Some(target) = slf.filter_seat {
                            if pid == target {
                                if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                    continue;
                                }

                                let py = slf.py();
                                return Ok(Some(
                                    (obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                                ));
                            }
                        } else {
                            let py = slf.py();
                            return Ok(Some(
                                (pid, obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                            ));
                        }
                    }
                }
                Action::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    froms,
                } => {
                    let pid = *seat as u8;
                    let mut env_action = logged_call(*seat, *meld_type, tiles, froms);
                    let obs = slf._claim_observation(pid, &mut env_action, action)?;

                    slf.state.apply_log_action(action);
                    slf.idx += 1;

                    let env_action_3p = Action3P::from_action(env_action);
                    if let Some(target) = slf.filter_seat {
                        if pid == target {
                            if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                continue;
                            }
                            let py = slf.py();
                            return Ok(Some(
                                (obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                            ));
                        }
                    } else {
                        let py = slf.py();
                        return Ok(Some(
                            (pid, obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                }
                Action::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    ..
                } => {
                    let pid = *seat as u8;
                    let atype = match meld_type {
                        MeldType::Ankan => crate::action::ActionType::Ankan,
                        MeldType::Kakan => crate::action::ActionType::Kakan,
                        _ => crate::action::ActionType::Ankan,
                    };

                    let env_action = match atype {
                        crate::action::ActionType::Ankan => {
                            let t34 = tiles[0] / 4;
                            let lowest = t34 * 4;
                            let consume = vec![lowest, lowest + 1, lowest + 2, lowest + 3];
                            EnvAction::new(atype, Some(lowest), consume, None)
                        }
                        crate::action::ActionType::Kakan => {
                            let t34 = tiles[0] / 4;
                            let tile = tiles[0];
                            let mut consume = Vec::new();
                            for m in &slf.state.players[pid as usize].melds {
                                if m.meld_type == MeldType::Pon && m.tiles[0] / 4 == t34 {
                                    consume = m.tiles.clone();
                                    break;
                                }
                            }
                            EnvAction::new(atype, Some(tile), consume, None)
                        }
                        _ => {
                            let tile = tiles.first().copied();
                            EnvAction::new(atype, tile, tiles.to_vec(), None)
                        }
                    };

                    let obs = slf.state.get_observation_for_replay(
                        pid,
                        &env_action,
                        &format!("{:?}", action),
                    )?;

                    // Collect pass observations for players who could have
                    // ronned this kan (chankan / kokushi on ankan) but didn't.
                    // Live play opens the window before an ankan is applied,
                    // but after a kakan is applied.
                    let is_ankan = atype == crate::action::ActionType::Ankan;
                    if is_ankan && let Some(ron_tile) = env_action.tile {
                        let ronners = slf.state._kan_ron_candidates(pid, ron_tile, true);
                        let next_idx = slf.idx + 1;
                        slf._collect_kan_pass_observations(
                            pid, ron_tile, &ronners, next_idx, atype,
                        );
                    }

                    slf.state.apply_log_action(action);
                    slf.idx += 1;

                    if !is_ankan && let Some(ron_tile) = env_action.tile {
                        if !slf.state.rule.chankan_precedes_pending_kan_dora {
                            slf._apply_following_doras();
                        }
                        let ronners = slf.state._kan_ron_candidates(pid, ron_tile, false);
                        let next_idx = slf.idx;
                        slf._collect_kan_pass_observations(
                            pid, ron_tile, &ronners, next_idx, atype,
                        );
                    }

                    let env_action_3p = Action3P::from_action(env_action);
                    if let Some(target) = slf.filter_seat {
                        if pid == target {
                            if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                continue;
                            }
                            let py = slf.py();
                            return Ok(Some(
                                (obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                            ));
                        }
                    } else {
                        let py = slf.py();
                        return Ok(Some(
                            (pid, obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                }
                Action::Hule { hules } => {
                    // One step per winner; every winner decides on the state
                    // before the win is applied.
                    let mut stashed = std::mem::take(&mut slf.pending_ron_obs);
                    let mut steps = Vec::with_capacity(hules.len());
                    for hule in hules {
                        let pid = hule.seat as u8;
                        // A win by anyone but the player in turn is a ron.
                        let is_tsumo = hule.zimo && pid == slf.state.current_player;
                        let mut env_action =
                            logged_win(pid, is_tsumo, slf.state.drawn_tile, slf.state.last_discard);
                        let obs = match stashed.iter().position(|(seat, _)| *seat == pid) {
                            Some(i) => stashed.swap_remove(i).1,
                            None => slf._claim_observation(pid, &mut env_action, action)?,
                        };
                        steps.push((pid, obs, env_action));
                    }

                    slf.state.apply_log_action(action);
                    slf.idx += 1;

                    steps.reverse();
                    let Some((pid, obs, env_action)) = steps.pop() else {
                        continue;
                    };
                    slf.pending_ron_steps = steps;

                    let env_action_3p = Action3P::from_action(env_action);
                    if let Some(target) = slf.filter_seat {
                        if pid == target {
                            if slf.skip_single_action && obs._legal_actions.len() <= 1 {
                                continue;
                            }
                            let py = slf.py();
                            return Ok(Some(
                                (obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                            ));
                        }
                    } else {
                        let py = slf.py();
                        return Ok(Some(
                            (pid, obs, env_action_3p).into_pyobject(py)?.unbind().into(),
                        ));
                    }
                }
            }
        }
    }
}

#[cfg_attr(
    feature = "python",
    pyclass(name = "Kyoku", module = "riichienv._riichienv", from_py_object)
)]
#[derive(Clone)]
pub struct LogKyoku {
    pub scores: Vec<i32>,
    pub doras: Vec<u8>,
    pub ura_doras: Vec<u8>,
    pub hands: Vec<Vec<u8>>,
    pub chang: u8,
    pub ju: u8,
    pub ben: u8,
    pub liqibang: u8,
    pub left_tile_count: u8,
    pub end_scores: Vec<i32>,
    pub wliqi: Vec<bool>,
    pub paishan: Option<String>,
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) actions: Arc<[Action]>,
    /// Original events when a mixed-format log repeats a dora reveal.
    #[cfg(feature = "python")]
    recorded_actions: Option<Arc<[Action]>>,
    pub rule: crate::rule::GameRule,
    pub game_end_scores: Option<Vec<i32>>,
}

#[cfg(feature = "python")]
#[pymethods]
impl LogKyoku {
    #[getter]
    fn get_scores(&self) -> Vec<i32> {
        self.scores.clone()
    }
    #[getter]
    fn get_doras(&self) -> Vec<u8> {
        self.doras.clone()
    }
    #[getter]
    fn get_ura_doras(&self) -> Vec<u8> {
        self.ura_doras.clone()
    }
    #[getter]
    fn get_hands(&self) -> Vec<Vec<u8>> {
        self.hands.clone()
    }
    #[getter]
    fn get_chang(&self) -> u8 {
        self.chang
    }
    #[getter]
    fn get_ju(&self) -> u8 {
        self.ju
    }
    #[getter]
    fn get_ben(&self) -> u8 {
        self.ben
    }
    #[getter]
    fn get_liqibang(&self) -> u8 {
        self.liqibang
    }
    #[getter]
    fn get_left_tile_count(&self) -> u8 {
        self.left_tile_count
    }
    #[getter]
    fn get_end_scores(&self) -> Vec<i32> {
        self.end_scores.clone()
    }
    #[getter]
    fn get_wliqi(&self) -> Vec<bool> {
        self.wliqi.clone()
    }
    #[getter]
    fn get_paishan(&self) -> Option<String> {
        self.paishan.clone()
    }
    #[getter]
    fn get_rule(&self) -> crate::rule::GameRule {
        self.rule
    }
    #[getter]
    fn get_game_end_scores(&self) -> Option<Vec<i32>> {
        self.game_end_scores.clone()
    }

    fn take_win_result_contexts(&self) -> PyResult<WinResultContextIterator> {
        Ok(WinResultContextIterator::new(self.clone()))
    }

    #[pyo3(signature = (seat=None, rule=None, skip_single_action=None))]
    fn steps(
        &self,
        py: Python<'_>,
        seat: Option<u8>,
        rule: Option<crate::rule::GameRule>,
        skip_single_action: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let rule = rule.unwrap_or(self.rule);
        let skip_single_action = skip_single_action.unwrap_or(true);
        let is_3p = self.scores.len() == 3;

        let bakaze = match self.chang {
            0 => crate::types::Wind::East,
            1 => crate::types::Wind::South,
            2 => crate::types::Wind::West,
            3 => crate::types::Wind::North,
            _ => crate::types::Wind::East,
        } as u8;

        let mut wall = None;
        if let Some(p_hex) = &self.paishan
            && let Ok(w) = hex::decode(p_hex)
        {
            wall = Some(w);
        }

        let doras = self.doras.clone();
        let np = if is_3p { 3usize } else { 4usize };

        let mut oya_idx = (self.ju % np as u8) as usize;
        for (i, h) in self.hands.iter().enumerate() {
            if h.len() == 14 {
                oya_idx = i;
                break;
            }
        }
        let oya = oya_idx as u8;

        if is_3p {
            let mut state = crate::state_3p::GameState3P::new(0, false, None, 0, rule);
            let initial_scores: [i32; 3] = self.scores.clone().try_into().unwrap_or([35000; 3]);

            state._initialize_round(
                oya,
                bakaze,
                self.ben,
                self.liqibang as u32,
                wall,
                Some(initial_scores.to_vec()),
            );

            for (i, h) in self.hands.iter().enumerate() {
                if i < 3 {
                    state.players[i].hand = h.clone();
                }
            }

            if state.players[oya_idx].hand.len() == 14 {
                let mut dt = state.players[oya_idx].hand.last().copied();
                if let Some(first_action) = self.actions.first() {
                    match first_action {
                        Action::Hule { hules } => {
                            if let Some(h) = hules.iter().find(|h| h.seat == oya_idx && h.zimo) {
                                dt = Some(h.hu_tile);
                            }
                        }
                        Action::DiscardTile { seat, tile, .. } => {
                            if *seat == oya_idx {
                                dt = Some(*tile);
                            }
                        }
                        Action::AnGangAddGang { seat, tiles, .. } => {
                            if *seat == oya_idx {
                                dt = tiles.first().copied();
                            }
                        }
                        _ => {}
                    }
                }
                state.drawn_tile = dt;
                state.needs_tsumo = false;
            } else {
                // 13-tile oya (MJAI from convert.py: separate tsumo event for 14th tile)
                // _initialize_round already popped oya's 14th tile from wall;
                // push it back since the log will provide it as a DealTile event.
                if let Some(dt) = state.drawn_tile {
                    state.wall.tiles.push(dt);
                    state.wall.drawable_count += 1;
                }
                state.drawn_tile = None;
                state.needs_tsumo = true;
            }

            for p in state.players.iter_mut() {
                p.hand.sort();
            }
            state.wall.dora_indicators = doras;

            // Note: 3P GameState3P does not support seq caching yet
            let iter = KyokuStepIterator3P {
                state,
                actions: self.actions.clone(),
                idx: 0,
                pending_action: None,
                filter_seat: seat,
                skip_single_action,
                pending_pass_obs: Vec::new(),
                pending_ron_obs: Vec::new(),
                pending_ron_steps: Vec::new(),
                deferred_doras: Vec::new(),
            };
            Ok(Py::new(py, iter)?.into_any())
        } else {
            let mut state = crate::state::GameState::new(0, false, None, 0, rule);
            let initial_scores: [i32; 4] = self.scores.clone().try_into().unwrap_or([25000; 4]);

            state._initialize_round(
                oya,
                bakaze,
                self.ben,
                self.liqibang as u32,
                wall,
                Some(initial_scores.to_vec()),
            );

            for (i, h) in self.hands.iter().enumerate() {
                state.players[i].hand = h.clone();
            }

            if state.players[oya_idx].hand.len() == 14 {
                let mut dt = state.players[oya_idx].hand.last().copied();
                if let Some(first_action) = self.actions.first() {
                    match first_action {
                        Action::Hule { hules } => {
                            if let Some(h) = hules.iter().find(|h| h.seat == oya_idx && h.zimo) {
                                dt = Some(h.hu_tile);
                            }
                        }
                        Action::DiscardTile { seat, tile, .. } => {
                            if *seat == oya_idx {
                                dt = Some(*tile);
                            }
                        }
                        Action::AnGangAddGang { seat, tiles, .. } => {
                            if *seat == oya_idx {
                                dt = tiles.first().copied();
                            }
                        }
                        Action::ChiPengGang {
                            seat,
                            tiles,
                            meld_type,
                            ..
                        } => {
                            if *seat == oya_idx && *meld_type == MeldType::Ankan {
                                dt = tiles.first().copied();
                            }
                        }
                        _ => {}
                    }
                }
                state.drawn_tile = dt;
                state.needs_tsumo = false;
            } else {
                // 13-tile oya (MJAI from convert.py: separate tsumo event for 14th tile)
                // _initialize_round already popped oya's 14th tile from wall;
                // push it back since the log will provide it as a DealTile event.
                if let Some(dt) = state.drawn_tile {
                    state.wall.tiles.push(dt);
                    state.wall.drawable_count += 1;
                }
                state.drawn_tile = None;
                state.needs_tsumo = true;
            }

            for p in state.players.iter_mut() {
                p.hand.sort();
            }
            state.wall.dora_indicators = doras;

            if state.wall.tiles.len() == 136 {
                let total_hand_tiles: usize = state.players.iter().map(|p| p.hand.len()).sum();
                for _ in 0..total_hand_tiles {
                    if !state.wall.tiles.is_empty() {
                        state.wall.tiles.pop();
                    }
                }
            }

            let iter = KyokuStepIterator {
                state,
                actions: self.actions.clone(),
                idx: 0,
                pending_action: None,
                filter_seat: seat,
                pending_pass_obs: Vec::new(),
                pending_ron_obs: Vec::new(),
                pending_ron_steps: Vec::new(),
                deferred_doras: Vec::new(),
                skip_single_action,
            };
            Ok(Py::new(py, iter)?.into_any())
        }
    }

    fn events(&self, py: Python) -> PyResult<Py<PyAny>> {
        let events = PyList::empty(py);

        // Name: NewRound
        let nr_event = PyDict::new(py);
        nr_event.set_item("name", "NewRound")?;
        let nr_data = PyDict::new(py);

        nr_data.set_item("scores", self.scores.clone())?;

        if !self.doras.is_empty() {
            let d_list = PyList::new(py, self.doras.iter().map(|t| TileConverter::to_string(*t)))?;

            nr_data.set_item("doras", d_list)?;
        } else {
            nr_data.set_item("doras", PyList::empty(py))?;
        }

        if let Some(first) = self.doras.first() {
            nr_data.set_item("dora_marker", TileConverter::to_string(*first))?;
        }

        for i in 0..self.hands.len() {
            let hand_list = PyList::new(
                py,
                self.hands[i].iter().map(|t| TileConverter::to_string(*t)),
            )?;

            nr_data.set_item(format!("tiles{}", i), hand_list)?;
        }

        // The Mahjong Soul NewRound schema has a fourth hand slot even in sanma.
        if self.hands.len() == 3 {
            nr_data.set_item("tiles3", PyList::empty(py))?;
        }

        nr_data.set_item("chang", self.chang)?;
        nr_data.set_item("ju", self.ju)?;
        nr_data.set_item("ben", self.ben)?;
        nr_data.set_item("liqibang", self.liqibang)?;
        nr_data.set_item("left_tile_count", self.left_tile_count)?;

        if !self.ura_doras.is_empty() {
            let ud_list = PyList::new(
                py,
                self.ura_doras.iter().map(|t| TileConverter::to_string(*t)),
            )?;

            nr_data.set_item("ura_doras", ud_list)?;
        }

        if let Some(paishan_str) = &self.paishan {
            nr_data.set_item("paishan", paishan_str)?;
        }

        nr_event.set_item("data", nr_data)?;
        events.append(nr_event)?;

        // Actions
        for action in self.recorded_actions.as_deref().unwrap_or(&self.actions) {
            let a_event = PyDict::new(py);
            let a_data = PyDict::new(py);

            match action {
                Action::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    is_wliqi,
                    doras,
                } => {
                    a_event.set_item("name", "DiscardTile")?;
                    a_data.set_item("seat", seat)?;
                    a_data.set_item("tile", TileConverter::to_string(*tile))?;
                    a_data.set_item("is_liqi", is_liqi)?;
                    a_data.set_item("is_wliqi", is_wliqi)?;
                    if let Some(d) = doras {
                        let d_list =
                            PyList::new(py, d.iter().map(|t| TileConverter::to_string(*t)))?;

                        a_data.set_item("doras", d_list)?;
                    }
                }
                Action::DealTile {
                    seat,
                    tile,
                    doras,
                    left_tile_count,
                } => {
                    a_event.set_item("name", "DealTile")?;
                    a_data.set_item("seat", seat)?;
                    a_data.set_item("tile", TileConverter::to_string(*tile))?;
                    if let Some(d) = doras {
                        let d_list =
                            PyList::new(py, d.iter().map(|t| TileConverter::to_string(*t)))?;
                        a_data.set_item("doras", d_list)?;
                    }
                    if let Some(ltc) = left_tile_count {
                        a_data.set_item("left_tile_count", ltc)?;
                    }
                }
                Action::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    froms,
                } => {
                    a_event.set_item("name", "ChiPengGang")?;
                    a_data.set_item("seat", seat)?;
                    let mt_int = match meld_type {
                        MeldType::Chi => 0,
                        MeldType::Pon => 1,
                        MeldType::Daiminkan => 2,
                        MeldType::Ankan => 3,
                        MeldType::Kakan => 2,
                    };
                    a_data.set_item("type", mt_int)?;
                    let t_list =
                        PyList::new(py, tiles.iter().map(|t| TileConverter::to_string(*t)))?;

                    a_data.set_item("tiles", t_list)?;
                    a_data.set_item("froms", froms.clone())?;
                }

                Action::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    tile_raw_id: _,
                    doras,
                } => {
                    a_event.set_item("name", "AnGangAddGang")?;
                    a_data.set_item("seat", seat)?;
                    let mt_int = match meld_type {
                        MeldType::Ankan => 3,
                        _ => 2,
                    };
                    a_data.set_item("type", mt_int)?;
                    if let Some(first) = tiles.first() {
                        a_data.set_item("tiles", TileConverter::to_string(*first))?;
                    }
                    if let Some(d) = doras {
                        let d_list =
                            PyList::new(py, d.iter().map(|t| TileConverter::to_string(*t)))?;
                        a_data.set_item("doras", d_list)?;
                    }
                }
                Action::Hule { hules } => {
                    a_event.set_item("name", "Hule")?;
                    let h_list = PyList::empty(py);
                    for h in hules {
                        let h_dict = PyDict::new(py);
                        let ht_str = TileConverter::to_string(h.hu_tile);
                        h_dict.set_item("seat", h.seat)?;
                        h_dict.set_item("hu_tile", ht_str)?;
                        h_dict.set_item("zimo", h.zimo)?;
                        h_dict.set_item("count", h.count)?;
                        h_dict.set_item("fu", h.fu)?;
                        let f_list = PyList::empty(py);
                        for f_id in &h.fans {
                            let f_dict = PyDict::new(py);
                            f_dict.set_item("id", f_id)?;
                            f_list.append(f_dict)?;
                        }
                        h_dict.set_item("fans", f_list)?;
                        h_dict.set_item("point_rong", h.point_rong)?;
                        h_dict.set_item("point_zimo_qin", h.point_zimo_qin)?;
                        h_dict.set_item("point_zimo_xian", h.point_zimo_xian)?;
                        h_dict.set_item("yiman", h.yiman)?;
                        if let Some(ld) = &h.li_doras {
                            let ld_list =
                                PyList::new(py, ld.iter().map(|t| TileConverter::to_string(*t)))?;
                            h_dict.set_item("li_doras", ld_list)?;
                        }
                        h_list.append(h_dict)?;
                    }
                    a_data.set_item("hules", h_list)?;
                }
                Action::Dora { dora_marker } => {
                    a_event.set_item("name", "Dora")?;
                    a_data.set_item("dora_marker", TileConverter::to_string(*dora_marker))?;
                }
                Action::BaBei { seat, moqie, doras } => {
                    a_event.set_item("name", "BaBei")?;
                    a_data.set_item("seat", seat)?;
                    a_data.set_item("moqie", moqie)?;
                    if let Some(d) = doras {
                        let d_list =
                            PyList::new(py, d.iter().map(|t| TileConverter::to_string(*t)))?;
                        a_data.set_item("doras", d_list)?;
                    }
                }
                Action::NoTile => {
                    a_event.set_item("name", "NoTile")?;
                }
                Action::LiuJu {
                    lj_type,
                    seat,
                    tiles,
                } => {
                    a_event.set_item("name", "LiuJu")?;
                    a_data.set_item("type", lj_type)?;
                    a_data.set_item("seat", seat)?;
                    let t_strs: Vec<String> =
                        tiles.iter().map(|t| TileConverter::to_string(*t)).collect();
                    a_data.set_item("tiles", t_strs)?;
                }
                Action::Other(_) => {
                    continue;
                }
            }
            a_event.set_item("data", a_data)?;
            events.append(a_event)?;
        }

        Ok(events.into())
    }

    fn grp_features(&self, py: Python) -> PyResult<Py<PyAny>> {
        let features = PyDict::new(py);
        features.set_item("chang", self.chang)?;
        features.set_item("ju", self.ju)?;
        features.set_item("ben", self.ben)?;
        features.set_item("liqibang", self.liqibang)?;
        features.set_item("scores", self.scores.clone())?;
        features.set_item("end_scores", self.end_scores.clone())?;
        features.set_item("wliqi", self.wliqi.clone())?;

        // Calculate delta_scores
        let mut delta_scores = Vec::new();
        if self.scores.len() == self.end_scores.len() {
            for i in 0..self.scores.len() {
                delta_scores.push(self.end_scores[i] - self.scores[i]);
            }
        }
        features.set_item("delta_scores", delta_scores)?;

        Ok(features.into())
    }

    fn take_grp_features(&self, py: Python) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);

        // Basic Integers
        dict.set_item("chang", self.chang)?;
        dict.set_item("ju", self.ju)?;
        dict.set_item("ben", self.ben)?;
        dict.set_item("liqibang", self.liqibang)?;

        let initial_scores = &self.scores;
        // Default to initial scores if end scores not populated (e.g. last round in some logs, or incomplete data)
        let end_scores = if self.end_scores.is_empty() {
            initial_scores
        } else {
            &self.end_scores
        };

        // Helper to calc ranks: 0..3 (0 is top)
        fn get_ranks(scores: &[i32]) -> Vec<i32> {
            let mut indexed: Vec<(usize, i32)> = scores.iter().copied().enumerate().collect();
            // Sort descending by score. Then by seat index (lower seat index wins ties)
            indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut ranks = vec![0; scores.len()];
            for (rank, (seat, _)) in indexed.into_iter().enumerate() {
                ranks[seat] = rank as i32;
            }
            ranks
        }

        let initial_ranks = get_ranks(initial_scores);
        let end_ranks = get_ranks(end_scores);

        let delta_scores: Vec<i32> = initial_scores
            .iter()
            .zip(end_scores.iter())
            .map(|(s, e)| e - s)
            .collect();
        let delta_ranks: Vec<i32> = initial_ranks
            .iter()
            .zip(end_ranks.iter())
            .map(|(s, e)| e - s)
            .collect();

        dict.set_item("round_initial_scores", initial_scores.clone())?;
        dict.set_item("round_end_scores", end_scores.clone())?;
        dict.set_item("round_delta_scores", delta_scores)?;

        dict.set_item("round_initial_ranks", initial_ranks)?;
        dict.set_item("round_end_ranks", end_ranks.clone())?;
        dict.set_item("round_delta_ranks", delta_ranks)?;

        if let Some(final_scores) = &self.game_end_scores {
            let final_ranks = get_ranks(final_scores);
            dict.set_item("final_ranks", final_ranks)?;
        } else {
            dict.set_item("final_ranks", end_ranks)?;
        }

        for (i, hand) in self.hands.iter().enumerate() {
            let hand_u32: Vec<u32> = hand.iter().map(|&x| x as u32).collect();
            dict.set_item(format!("player{}_initial_hand_tids", i), hand_u32)?;
        }

        Ok(dict.into())
    }
}

#[cfg(feature = "python")]
#[pyclass(module = "riichienv._riichienv")]
pub struct WinResultContextIterator {
    kyoku: LogKyoku,
    action_index: usize,
    pending_win_results: Vec<WinResultContext>,
    melds: Vec<Vec<Meld>>,
    current_hands: Vec<Vec<u8>>,
    liqi: Vec<bool>,
    wliqi: Vec<bool>,
    ippatsu: Vec<bool>,
    is_first_turn: Vec<bool>,
    robbed_declaration: Option<ActionType>,
    current_doras: Vec<u8>,
    _current_liqibang: u8,
    current_left_tile_count: u8,
    wall: Vec<u8>,
    dora_count: u8,
    pending_minkan_doras: u8,
    kita_counts: Vec<u8>,
}

#[cfg(feature = "python")]
#[pymethods]
impl WinResultContextIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<WinResultContext> {
        slf.do_next()
    }
}

#[cfg(feature = "python")]
fn parse_paishan(s: &str) -> Vec<u8> {
    let mut wall = Vec::new();
    let mut chars = s.chars();
    while let (Some(n), Some(s_char)) = (chars.next(), chars.next()) {
        let mut t_str = String::with_capacity(2);
        t_str.push(n);
        t_str.push(s_char);
        wall.push(TileConverter::parse_tile_136(&t_str));
    }
    wall
}

#[cfg(feature = "python")]
impl WinResultContextIterator {
    pub fn new(kyoku: LogKyoku) -> Self {
        let wall = if let Some(ref p) = kyoku.paishan {
            parse_paishan(p)
        } else {
            Vec::new()
        };

        WinResultContextIterator {
            kyoku: kyoku.clone(),
            action_index: 0,
            pending_win_results: Vec::new(),
            melds: vec![Vec::new(); 4],
            current_hands: kyoku.hands.clone(),
            liqi: vec![false; 4],
            wliqi: vec![false; 4],
            ippatsu: vec![false; 4],
            is_first_turn: vec![true; 4],
            robbed_declaration: None,
            current_doras: kyoku.doras.clone(),
            _current_liqibang: kyoku.liqibang,
            current_left_tile_count: kyoku.left_tile_count,
            wall,
            dora_count: 1, // Initial Dora is always 1
            pending_minkan_doras: 0,
            kita_counts: vec![0; 4],
        }
    }

    fn _recalc_doras(&mut self) {
        if self.wall.is_empty() {
            return;
        }
        let len = self.wall.len();
        // Base index for 1st Dora: len - 5
        // Base index for 1st Ura: len - 6
        // Indicators shift by -2 for each additional Dora
        self.current_doras.clear();
        for i in 0..self.dora_count {
            let offset = (i as usize) * 2;
            if len >= 5 + offset {
                let idx = len - 5 - offset;
                self.current_doras.push(self.wall[idx]);
            }
        }
    }

    fn _sync_doras_with_wall(&mut self) {
        if self.wall.is_empty() {
            return;
        }
        // If log has more doras, trust log and sync count
        if self.current_doras.len() > self.dora_count as usize {
            self.dora_count = self.current_doras.len() as u8;
            self.pending_minkan_doras = 0; // Log subsumes pending
        }
        // If count expects more doras, recalc from wall (Fixes Ankan bug)
        else if (self.dora_count as usize) > self.current_doras.len() {
            self._recalc_doras();
        }
    }

    fn _get_ura_indicators(&self) -> Vec<u8> {
        if self.wall.is_empty() {
            return Vec::new(); // Fallback or empty if no paishan
        }
        let mut uras = Vec::new();
        let len = self.wall.len();
        for i in 0..self.dora_count {
            let offset = (i as usize) * 2;
            if len >= 6 + offset {
                let idx = len - 6 - offset;
                uras.push(self.wall[idx]);
            }
        }
        uras
    }

    fn declaration_was_robbed(&self, declarer: usize) -> bool {
        kan_response(&self.kyoku.actions[self.action_index..], declarer, false)
            .is_some_and(|winners| winners.iter().any(|h| h.seat != declarer))
    }

    fn won_on_replacement_draw(&self, winner: usize) -> bool {
        let mut prior = self.kyoku.actions[..self.action_index - 1]
            .iter()
            .rev()
            .filter(|a| !matches!(a, Action::Dora { .. } | Action::Other(_)));
        matches!(prior.next(), Some(Action::DealTile { seat, .. }) if *seat == winner)
            && matches!(prior.next(),
                Some(Action::AnGangAddGang { seat, .. }
                    | Action::BaBei { seat, .. }
                    | Action::ChiPengGang { seat, meld_type: MeldType::Daiminkan, .. })
                    if *seat == winner)
    }

    pub fn do_next(&mut self) -> Option<WinResultContext> {
        if !self.pending_win_results.is_empty() {
            return Some(self.pending_win_results.remove(0));
        }

        while self.action_index < self.kyoku.actions.len() {
            let action = &self.kyoku.actions[self.action_index];
            self.action_index += 1;

            match action {
                Action::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    is_wliqi,
                    doras,
                } => {
                    if *is_wliqi {
                        self.wliqi[*seat] = true;
                        self.ippatsu[*seat] = true;
                    }
                    if *is_liqi {
                        self.liqi[*seat] = true;
                        self.ippatsu[*seat] = true;
                    }
                    if !*is_liqi {
                        self.ippatsu[*seat] = false;
                    }
                    self.is_first_turn[*seat] = false;

                    TileConverter::match_and_remove_u8(&mut self.current_hands[*seat], *tile);

                    if let Some(d) = doras {
                        self.current_doras = d.clone();
                    }

                    // Discard reveals pending
                    if self.pending_minkan_doras > 0 {
                        self.dora_count += self.pending_minkan_doras;
                        self.pending_minkan_doras = 0;
                    }

                    self._sync_doras_with_wall();
                }
                Action::DealTile {
                    seat,
                    tile,
                    doras,
                    left_tile_count,
                } => {
                    self.current_hands[*seat].push(*tile);
                    if let Some(c) = left_tile_count {
                        self.current_left_tile_count = *c;
                    } else if self.current_left_tile_count > 0 {
                        self.current_left_tile_count -= 1;
                    }

                    if let Some(d) = doras {
                        self.current_doras = d.clone();
                    }
                    self._sync_doras_with_wall();
                }
                Action::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    froms,
                } => {
                    self.ippatsu = vec![false; 4];
                    self.is_first_turn = vec![false; 4];

                    for (i, t) in tiles.iter().enumerate() {
                        if i < froms.len() && froms[i] == *seat {
                            TileConverter::match_and_remove_u8(&mut self.current_hands[*seat], *t);
                        }
                    }
                    // Infer from_who from cpg_action if possible, or default to -1
                    let mut from_who = -1;
                    for &f in froms {
                        if f != *seat {
                            from_who = f as i8;
                            break;
                        }
                    }
                    let ct = tiles
                        .iter()
                        .zip(froms.iter())
                        .find(|&(_, &f)| f != *seat)
                        .map(|(&t, _)| t);
                    self.melds[*seat].push(Meld {
                        meld_type: *meld_type,
                        tiles: tiles.clone(),
                        opened: true,
                        from_who,
                        called_tile: ct,
                    });
                    if *meld_type == MeldType::Daiminkan {
                        // New Kan flushes pending
                        if self.pending_minkan_doras > 0 {
                            self.dora_count += self.pending_minkan_doras;
                            self.pending_minkan_doras = 0;
                        }
                        // Add this Kan to pending
                        self.pending_minkan_doras += 1;
                    }
                }
                Action::Dora { dora_marker } => {
                    if self.wall.is_empty() {
                        self.current_doras.push(*dora_marker);
                    } else {
                        // Dora action consumes pending if matches?
                        // Or just increments?
                        // Safer to increment and clear pending to avoid double count.
                        // But Action::Dora implies "One Dora".
                        // If we have 2 pending, and 1 Dora event...
                        // Usually events are specific.
                        self.dora_count += 1;
                        if self.pending_minkan_doras > 0 {
                            self.pending_minkan_doras -= 1;
                        }
                        self._sync_doras_with_wall();
                    }
                }
                Action::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    tile_raw_id,
                    doras,
                } => {
                    if self.declaration_was_robbed(*seat) {
                        if *meld_type == MeldType::Ankan {
                            // Kokushi wins before the closed kan resolves or reveals any dora.
                            self.robbed_declaration = Some(ActionType::Ankan);
                            continue;
                        }
                        self.robbed_declaration = Some(ActionType::Kakan);
                        if self.kyoku.rule.chankan_precedes_pending_kan_dora {
                            continue;
                        }
                    } else {
                        self.ippatsu.fill(false);
                        self.is_first_turn.fill(false);
                    }
                    if let Some(d) = doras {
                        self.current_doras = d.clone();
                    }

                    // New Kan flushes pending (for previous Minkan)
                    if self.pending_minkan_doras > 0 {
                        self.dora_count += self.pending_minkan_doras;
                        self.pending_minkan_doras = 0;
                    }

                    if *meld_type == MeldType::Ankan {
                        let target_34 = *tile_raw_id;
                        for _ in 0..4 {
                            if let Some(pos) = self.current_hands[*seat]
                                .iter()
                                .position(|x| *x / 4 == target_34)
                            {
                                self.current_hands[*seat].remove(pos);
                            }
                        }

                        let mut m_tiles = vec![
                            target_34 * 4,
                            target_34 * 4 + 1,
                            target_34 * 4 + 2,
                            target_34 * 4 + 3,
                        ];
                        // Correct for red tiles
                        if target_34 == 4 {
                            m_tiles = vec![16, 17, 18, 19];
                        } else if target_34 == 13 {
                            m_tiles = vec![52, 53, 54, 55];
                        } else if target_34 == 22 {
                            m_tiles = vec![88, 89, 90, 91];
                        }

                        self.melds[*seat].push(Meld {
                            meld_type: *meld_type,
                            tiles: m_tiles,
                            opened: false,
                            from_who: -1,
                            called_tile: None,
                        });

                        // Ankan: Immediate Reveal
                        if !self.wall.is_empty() {
                            self.dora_count += 1;
                        }
                    } else {
                        let mut upgraded = false;
                        for m in self.melds[*seat].iter_mut() {
                            if m.meld_type == MeldType::Pon && (m.tiles[0] / 4 == tiles[0] / 4) {
                                m.meld_type = MeldType::Kakan;
                                m.tiles.push(tiles[0]);
                                upgraded = true;
                                break;
                            }
                        }
                        if !upgraded {
                            self.melds[*seat].push(Meld {
                                meld_type: *meld_type,
                                tiles: tiles.clone(),
                                opened: true,
                                from_who: -1,
                                called_tile: None,
                            });
                        }
                        TileConverter::match_and_remove_u8(
                            &mut self.current_hands[*seat],
                            tiles[0],
                        );
                        // AddGang: Reveal Late (pending)
                        self.pending_minkan_doras += 1;
                    }
                    self._sync_doras_with_wall();
                }
                Action::BaBei { seat, doras, .. } => {
                    if self.declaration_was_robbed(*seat) {
                        self.robbed_declaration = Some(ActionType::Kita);
                    } else {
                        self.ippatsu.fill(false);
                    }
                    self.is_first_turn = vec![false; 4];
                    // Remove a North tile (z4 = tile_34=30) from hand
                    let north_34: u8 = 30;
                    if let Some(pos) = self.current_hands[*seat]
                        .iter()
                        .position(|x| *x / 4 == north_34)
                    {
                        self.current_hands[*seat].remove(pos);
                    }
                    self.kita_counts[*seat] += 1;
                    if let Some(d) = doras {
                        self.current_doras = d.clone();
                        self._sync_doras_with_wall();
                    }
                }
                Action::Hule { hules } => {
                    let robbed = self.robbed_declaration.take();
                    for hule_data in hules {
                        let seat = hule_data.seat;
                        let win_tile = hule_data.hu_tile;

                        let is_zimo = hule_data.zimo;
                        let rinshan = is_zimo && self.won_on_replacement_draw(seat);

                        let mut hand_136 = self.current_hands[seat].clone();
                        let melds_136 = self.melds[seat].clone();

                        // `hands` always has four entries in MjSoul-format records.
                        let num_players = if self.kyoku.scores.len() == 3 { 3 } else { 4 };
                        let conditions = Conditions {
                            tsumo: is_zimo,
                            riichi: self.liqi[seat],
                            double_riichi: self.wliqi[seat],
                            ippatsu: self.ippatsu[seat],
                            haitei: (self.current_left_tile_count == 0) && is_zimo && !rinshan,
                            houtei: self.current_left_tile_count == 0 && !is_zimo,
                            rinshan,
                            chankan: !is_zimo
                                && matches!(robbed, Some(ActionType::Ankan | ActionType::Kakan)),
                            tsumo_first_turn: self.is_first_turn[seat] && is_zimo,
                            player_wind: (((seat + num_players - self.kyoku.ju as usize)
                                % num_players) as u8)
                                .into(),
                            round_wind: self.kyoku.chang.into(),
                            riichi_sticks: 0, // Not tracked in basic loop?
                            honba: 0,         // Not tracked
                            kita_count: self.kita_counts[seat],
                            is_sanma: num_players == 3,
                            num_players: num_players as u8,
                        };

                        if !is_zimo {
                            hand_136.push(win_tile);
                        }

                        let dora_indicators = self.current_doras.clone();
                        // Use calculated Ura Indicators if wall exists
                        let ura_indicators = if self.liqi[seat] {
                            if let Some(ref li) = hule_data.li_doras {
                                li.clone()
                            } else if !self.wall.is_empty() {
                                self._get_ura_indicators()
                            } else {
                                self.kyoku.ura_doras.clone()
                            }
                        } else {
                            vec![]
                        };

                        // Only the 3p evaluator counts kita as dora.
                        let actual_result = if num_players == 3 {
                            HandEvaluator3P::new(hand_136.clone(), melds_136.clone()).calc(
                                win_tile,
                                dora_indicators.clone(),
                                ura_indicators.clone(),
                                Some(conditions.clone()),
                            )
                        } else {
                            HandEvaluator::new(hand_136.clone(), melds_136.clone()).calc(
                                win_tile,
                                dora_indicators.clone(),
                                ura_indicators.clone(),
                                Some(conditions.clone()),
                            )
                        };

                        self.pending_win_results.push(WinResultContext {
                            seat: seat as u8,
                            tiles: hand_136,
                            melds: melds_136,
                            agari_tile: win_tile,
                            dora_indicators,
                            ura_indicators,
                            conditions,
                            expected_yaku: hule_data.fans.clone(),
                            expected_han: hule_data.count,
                            expected_fu: hule_data.fu,
                            actual: actual_result,
                        });
                    }
                    if !self.pending_win_results.is_empty() {
                        return Some(self.pending_win_results.remove(0));
                    }
                }
                _ => {}
            }
        }
        None
    }
}

#[cfg(feature = "python")]
#[pyclass(module = "riichienv._riichienv")]
pub struct WinResultContext {
    pub seat: u8,
    pub tiles: Vec<u8>,
    pub melds: Vec<Meld>,
    pub agari_tile: u8,
    pub dora_indicators: Vec<u8>,
    pub ura_indicators: Vec<u8>,
    pub conditions: Conditions,
    pub expected_yaku: Vec<u32>,
    pub expected_han: u32,
    pub expected_fu: u32,
    pub actual: WinResult,
}

#[cfg(feature = "python")]
#[pymethods]
impl WinResultContext {
    #[getter]
    pub fn seat(&self) -> u8 {
        self.seat
    }
    #[getter]
    pub fn tiles(&self) -> Vec<u32> {
        self.tiles.iter().map(|&t| t as u32).collect()
    }
    #[getter]
    pub fn melds(&self) -> Vec<Meld> {
        self.melds.clone()
    }
    #[getter]
    pub fn agari_tile(&self) -> u32 {
        self.agari_tile as u32
    }
    #[getter]
    pub fn dora_indicators(&self) -> Vec<u32> {
        self.dora_indicators.iter().map(|&t| t as u32).collect()
    }
    #[getter]
    pub fn ura_indicators(&self) -> Vec<u32> {
        self.ura_indicators.iter().map(|&t| t as u32).collect()
    }
    #[getter]
    pub fn conditions(&self) -> Conditions {
        self.conditions.clone()
    }
    #[getter]
    pub fn expected_yaku(&self) -> Vec<u32> {
        self.expected_yaku.clone()
    }
    #[getter]
    pub fn expected_han(&self) -> u32 {
        self.expected_han
    }
    #[getter]
    pub fn expected_fu(&self) -> u32 {
        self.expected_fu
    }
    #[getter]
    pub fn actual(&self) -> WinResult {
        self.actual.clone()
    }

    pub fn create_calculator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tiles = self.tiles.clone();
        let melds = self.melds.clone();
        if self.conditions.is_sanma {
            Ok(Py::new(py, HandEvaluator3P::new(tiles, melds))?.into_any())
        } else {
            Ok(Py::new(py, HandEvaluator::new(tiles, melds))?.into_any())
        }
    }

    #[pyo3(signature = (calculator, conditions=None))]
    fn calculate(
        &self,
        calculator: ReplayCalculator<'_>,
        conditions: Option<Conditions>,
    ) -> WinResult {
        let conditions = Some(conditions.unwrap_or_else(|| self.conditions.clone()));
        let doras = self.dora_indicators.clone();
        let uras = self.ura_indicators.clone();
        match calculator {
            ReplayCalculator::Four(calc) => calc.calc(self.agari_tile, doras, uras, conditions),
            ReplayCalculator::Three(calc) => calc.calc(self.agari_tile, doras, uras, conditions),
        }
    }
}

#[cfg(feature = "python")]
#[derive(FromPyObject)]
enum ReplayCalculator<'py> {
    Four(PyRef<'py, HandEvaluator>),
    Three(PyRef<'py, HandEvaluator3P>),
}

pub struct TileConverter {}

impl TileConverter {
    pub fn parse_tile(t: &str) -> (u8, bool) {
        if t.is_empty() {
            return (0, false);
        }
        let (num_str, suit) = t.split_at(1);
        let num: u8 = num_str.parse().unwrap_or(0);
        let is_aka = num == 0;
        let num = if is_aka { 5 } else { num };

        let id_34 = match suit {
            "m" => num - 1,
            "p" => 9 + num - 1,
            "s" => 18 + num - 1,
            "z" => 27 + num - 1,
            _ => 0,
        };

        (id_34, is_aka)
    }

    pub fn parse_tile_34(t: &str) -> (u8, bool) {
        Self::parse_tile(t)
    }

    pub fn parse_tile_136(t: &str) -> u8 {
        let (id_34, is_aka) = Self::parse_tile(t);
        if is_aka {
            match id_34 {
                4 => 16,
                13 => 52,
                22 => 88,
                _ => id_34 * 4,
            }
        } else if id_34 == 4 || id_34 == 13 || id_34 == 22 {
            id_34 * 4 + 1
        } else {
            id_34 * 4
        }
    }

    pub fn to_string(tile: u8) -> String {
        let t34 = tile / 4;
        let is_red = tile == 16 || tile == 52 || tile == 88;
        let suit_idx = t34 / 9;
        let num = t34 % 9 + 1;
        let suit = match suit_idx {
            0 => "m",
            1 => "p",
            2 => "s",
            3 => "z",
            _ => return "?".to_string(),
        };
        if is_red {
            return format!("0{}", suit);
        }
        let res = format!("{}{}", num, suit);
        res
    }

    pub fn match_and_remove_u8(hand: &mut Vec<u8>, target: u8) -> bool {
        if let Some(pos) = hand.iter().position(|x| *x == target) {
            hand.remove(pos);
            return true;
        }
        // Try other 136-ids of the same 34-tile if not found (for robustness)
        let target_34 = target / 4;
        if let Some(pos) = hand.iter().position(|x| *x / 4 == target_34) {
            hand.remove(pos);
            return true;
        }
        false
    }
}
