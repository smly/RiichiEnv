//! Decision points in event mode (`apply_mjai_event`).
//!
//! A decision point is a moment when the rules ask a seat to pick one of its legal
//! actions. It opens when the options are offered and stays open until that seat acts or
//! the round ends; `dora`, `reach_accepted` and another seat's `hora` (a multiple ron)
//! leave it open, while any other event that moves the game on closes it as a pass.
//!
//! With `validate_actions` on, an event chosen by a seat whose hand is known must be one
//! of the legal actions of its open decision point. Seats whose hands are hidden (`?`
//! tiles) are not offered anything and their actions are taken as given. With it off,
//! only the offers to claim or rob a tile are tracked, so that passing a ron is furiten.

use crate::action::{Action, ActionType};
use crate::parser::{mjai_to_tid, tid_to_mjai};
use crate::replay::mjai_replay::NINE_TERMINALS_DRAW;
use crate::replay::{MjaiEvent, validate_nine_terminals_seat};
use crate::rule::GameRule;

/// What an event does to the open decision points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// Leave every other seat's decision point open (`dora`, `reach_accepted`, `hora`).
    Keep,
    /// The game moved on: seats that did not act passed, and new decision points open.
    Refresh,
    /// No decision points survive (game or round boundaries).
    Clear,
}

/// In event mode a declaration and the previous kan's indicator arrive as separate
/// MJAI events. Dora changes the value of a winning hand, so responders must see
/// the indicator at the right time. It cannot supply a yaku or make a seat eligible.
#[derive(Debug, Clone, Default)]
pub(crate) struct DeferredRon {
    seats: Vec<u8>,
    indicators_due: usize,
}

impl DeferredRon {
    pub(crate) fn is_waiting(&self) -> bool {
        !self.seats.is_empty()
    }

    pub(crate) fn indicators_due(
        event: &MjaiEvent,
        rule: &GameRule,
        prior_kans: impl FnOnce() -> usize,
        visible: usize,
    ) -> usize {
        let reveal_first = match event {
            MjaiEvent::Kakan { .. } => !rule.chankan_precedes_pending_kan_dora,
            MjaiEvent::Kita { .. } => !rule.kita_ron_precedes_pending_kan_dora,
            _ => false,
        };
        if reveal_first {
            (1 + prior_kans()).saturating_sub(visible)
        } else {
            0
        }
    }

    pub(crate) fn update(
        &mut self,
        effect: Effect,
        dora: bool,
        indicators_due: usize,
        active_players: &mut Vec<u8>,
    ) -> Effect {
        if effect != Effect::Keep {
            self.seats.clear();
            self.indicators_due = indicators_due;
            if indicators_due > 0 {
                self.seats = std::mem::take(active_players);
            }
        } else if dora && self.indicators_due > 0 {
            self.indicators_due -= 1;
            if self.indicators_due == 0 && !self.seats.is_empty() {
                *active_players = std::mem::take(&mut self.seats);
                return Effect::Refresh;
            }
        }
        effect
    }
}

pub fn effect(event: &MjaiEvent) -> Effect {
    match event {
        MjaiEvent::StartGame { .. }
        | MjaiEvent::StartKyoku { .. }
        | MjaiEvent::Ryukyoku { .. }
        | MjaiEvent::EndKyoku
        | MjaiEvent::EndGame => Effect::Clear,
        MjaiEvent::Tsumo { .. }
        | MjaiEvent::Dahai { .. }
        | MjaiEvent::Chi { .. }
        | MjaiEvent::Pon { .. }
        | MjaiEvent::Kan { .. }
        | MjaiEvent::Ankan { .. }
        | MjaiEvent::Kakan { .. }
        | MjaiEvent::Reach { .. }
        | MjaiEvent::Kita { .. } => Effect::Refresh,
        MjaiEvent::Dora { .. }
        | MjaiEvent::ReachAccepted { .. }
        | MjaiEvent::Hora { .. }
        | MjaiEvent::Other => Effect::Keep,
    }
}

/// The seat that chose `event`, for the events that answer a decision point.
pub fn chooser(event: &MjaiEvent, current_player: u8) -> Option<usize> {
    match event {
        MjaiEvent::Dahai { actor, .. }
        | MjaiEvent::Chi { actor, .. }
        | MjaiEvent::Pon { actor, .. }
        | MjaiEvent::Kan { actor, .. }
        | MjaiEvent::Ankan { actor, .. }
        | MjaiEvent::Kakan { actor, .. }
        | MjaiEvent::Reach { actor }
        | MjaiEvent::Hora { actor, .. }
        | MjaiEvent::Kita { actor } => Some(*actor),
        MjaiEvent::Ryukyoku { actor, reason, .. }
            if reason.as_deref() == Some(NINE_TERMINALS_DRAW) =>
        {
            actor.or((current_player != u8::MAX).then_some(usize::from(current_player)))
        }
        _ => None,
    }
}

/// The seat whose discard `event` claims, for `chi`, `pon` and `daiminkan`.
fn claimed_from(event: &MjaiEvent) -> Option<usize> {
    match event {
        MjaiEvent::Chi { target, .. }
        | MjaiEvent::Pon { target, .. }
        | MjaiEvent::Kan { target, .. } => Some(*target),
        _ => None,
    }
}

/// Whether a hand dealt in `start_kyoku` is visible, i.e. has no `?` tiles.
pub fn hand_is_known(tehai: &[String]) -> bool {
    tehai.iter().all(|tile| mjai_to_tid(tile).is_some())
}

fn same_tile(tile: Option<u8>, pai: &str) -> bool {
    tile.is_some_and(|t| mjai_to_tid(pai).map(tid_to_mjai) == Some(tid_to_mjai(t)))
}

fn same_tiles(tiles: &[u8], consumed: &[String]) -> bool {
    let mut ours: Vec<String> = tiles.iter().map(|&t| tid_to_mjai(t)).collect();
    let mut theirs: Option<Vec<String>> = consumed
        .iter()
        .map(|c| mjai_to_tid(c).map(tid_to_mjai))
        .collect();
    ours.sort();
    if let Some(theirs) = theirs.as_mut() {
        theirs.sort();
    }
    theirs.is_some_and(|theirs| theirs == ours)
}

/// Whether the table's `event` is the legal `action`.
pub fn matches(action: &Action, event: &MjaiEvent) -> bool {
    match (action.action_type, event) {
        (ActionType::Discard, MjaiEvent::Dahai { pai, .. })
        | (ActionType::Kakan, MjaiEvent::Kakan { pai, .. }) => same_tile(action.tile, pai),
        (ActionType::Chi, MjaiEvent::Chi { pai, consumed, .. })
        | (ActionType::Pon, MjaiEvent::Pon { pai, consumed, .. })
        | (ActionType::Daiminkan, MjaiEvent::Kan { pai, consumed, .. }) => {
            same_tile(action.tile, pai) && same_tiles(&action.consume_tiles, consumed)
        }
        (ActionType::Ankan, MjaiEvent::Ankan { consumed, .. }) => {
            same_tiles(&action.consume_tiles, consumed)
        }
        (ActionType::KyushuKyuhai, MjaiEvent::Ryukyoku { reason, .. }) => {
            reason.as_deref() == Some(NINE_TERMINALS_DRAW)
        }
        (ActionType::Riichi, MjaiEvent::Reach { .. })
        | (ActionType::Kita, MjaiEvent::Kita { .. }) => true,
        (ActionType::Tsumo, MjaiEvent::Hora { actor, target, .. }) => actor == target,
        (ActionType::Ron, MjaiEvent::Hora { actor, target, .. }) => {
            actor != target && action.target == Some(*target as u8)
        }
        _ => false,
    }
}

/// Check `event` against the decision point of the seat that chose it. `discarder` is
/// the seat that made the last discard, the only one a call may claim from.
pub fn check(
    event: &MjaiEvent,
    known_hands: &[bool],
    decision_points: &[Vec<Action>],
    discarder: Option<usize>,
    chooser: Option<usize>,
) -> Result<(), String> {
    if matches!(event, MjaiEvent::Ryukyoku { reason: Some(reason), .. } if reason == NINE_TERMINALS_DRAW)
    {
        validate_nine_terminals_seat(chooser, known_hands.len())?;
    }
    let Some(seat) = chooser else {
        return Ok(());
    };
    if !known_hands.get(seat).copied().unwrap_or(false) {
        return Ok(());
    }
    let describe = || serde_json::to_string(event).unwrap_or_else(|_| format!("{event:?}"));
    let offered = &decision_points[seat];
    if offered.is_empty() {
        return Err(format!(
            "seat {seat} has no decision point but chose {}",
            describe()
        ));
    }
    if let Some(target) = claimed_from(event)
        && discarder != Some(target)
    {
        return Err(format!(
            "seat {seat} chose {}, but the last discard was not made by seat {target}",
            describe()
        ));
    }
    if offered.iter().any(|action| matches(action, event)) {
        return Ok(());
    }
    let legal: Vec<String> = offered.iter().map(Action::to_mjai).collect();
    Err(format!(
        "seat {seat} chose {}, which is not among its legal actions [{}]",
        describe(),
        legal.join(", ")
    ))
}
