//! Decision points for robbing a kan and for multiple ron, in both modes.
//!
//! Each position is an mjai script with every hand visible. Event mode applies the whole
//! script with `validate_actions` on and checks every action was legal (`last_error`
//! stays `None`); the wins are offered with it off as well. Self-play mode
//! applies the script up to the decision, then lets `step()` play the kan or discard and
//! the wins, and checks the `hora` events it logs.

use riichienv_core::action::{Action, ActionType};
use riichienv_core::replay::MjaiEvent;
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state_3p::GameState3P;
use serde_json::{Value, json};
use std::collections::HashMap;

/// The script up to the decision, the event that opens it, and the seats that win.
type Case = (Vec<Value>, Value, Vec<u8>);

fn kyoku(tehais: [&str; 4]) -> Vec<Value> {
    let tehais: Vec<Vec<&str>> = tehais.iter().map(|h| h.split(' ').collect()).collect();
    vec![
        json!({"type": "start_game", "id": 0}),
        json!({
            "type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
            "oya": 0, "scores": [25000, 25000, 25000, 25000], "dora_marker": "F",
            "tehais": tehais,
        }),
    ]
}

fn tsumo(actor: u8, pai: &str) -> Value {
    json!({"type": "tsumo", "actor": actor, "pai": pai})
}

fn dahai(actor: u8, pai: &str, tsumogiri: bool) -> Value {
    json!({"type": "dahai", "actor": actor, "pai": pai, "tsumogiri": tsumogiri})
}

fn hora(actor: u8, target: u8) -> Value {
    json!({"type": "hora", "actor": actor, "target": target})
}

/// Seat 1 pons the dealer's 6p, then adds the fourth 6p. Seat 3 waits on 3p/6p with
/// tanyao; passing the first 6p made it furiten only until its own next discard.
fn chankan() -> Case {
    let mut script = kyoku([
        "1m 9m 1p 9p 1s 9s E S W N P 2p 6p",
        "6p 6p 2m 2m 2m 7s 7s 7s 3p 3p 3p 8m 8m",
        "1m 9m 1p 9p 1s 9s E E S S W W N",
        "4p 5p 3m 4m 5m 6m 7m 8m 2s 3s 4s 5s 5s",
    ]);
    script.extend([
        tsumo(0, "C"),
        dahai(0, "6p", false),
        json!({"type": "pon", "actor": 1, "target": 0, "pai": "6p", "consumed": ["6p", "6p"]}),
        dahai(1, "8m", false),
        tsumo(2, "P"),
        dahai(2, "P", true),
        tsumo(3, "9s"),
        dahai(3, "9s", true),
        tsumo(0, "F"),
        dahai(0, "F", true),
        tsumo(1, "6p"),
    ]);
    let kan = json!({"type": "kakan", "actor": 1, "pai": "6p"});
    (script, kan, vec![3])
}

/// The dealer declares a closed kan of North; seat 3 waits on North for kokushi musou.
fn kokushi_ankan() -> Case {
    let mut script = kyoku([
        "N N N 2m 3m 5m 6m 8m 2p 4p 6p 7s 8s",
        "3p 3p 3p 4s 4s 4s 6m 6m 6m 2s 2s 7p 7p",
        "5s 5s 5s 8p 8p 8p 4m 4m 4m 3s 3s 6s 6s",
        "1m 9m 1p 9p 1s 9s E S W P F C C",
    ]);
    script.push(tsumo(0, "N"));
    let kan = json!({"type": "ankan", "actor": 0, "consumed": ["N", "N", "N", "N"]});
    (script, kan, vec![3])
}

/// The dealer's first discard is 5p; seats 1, 2 and (for a triple ron) 3 wait on it.
fn ron_on_5p(triple: bool) -> Case {
    let seat3 = if triple {
        "6p 7p 2p 3p 4p 4m 5m 6m 5s 5s 5s 3s 3s"
    } else {
        "9p 1s 2p 3p 4p 4m 5m 6m 5s 5s 5s 3s 3s"
    };
    let mut script = kyoku([
        "1m 9m 1p 9p 1s 9s E E S S W W 5p",
        "2m 3m 4m 5m 6m 7m 2s 3s 4s 6s 7s 8s 5p",
        "3p 4p 6p 7p 8p 3m 4m 5m 6m 7m 8m 8s 8s",
        seat3,
    ]);
    script.push(tsumo(0, "N"));
    let winners = if triple { vec![1, 2, 3] } else { vec![1, 2] };
    (script, dahai(0, "5p", false), winners)
}

fn cases() -> Vec<(&'static str, Case)> {
    vec![
        ("chankan", chankan()),
        ("kokushi_ankan", kokushi_ankan()),
        ("double_ron", ron_on_5p(false)),
        ("triple_ron", ron_on_5p(true)),
    ]
}

/// Apply `events` in event mode; with `validate`, each must be a legal action.
fn apply(events: &[Value], validate: bool) -> GameState {
    let mut state = GameState::new(1, false, None, 0, GameRule::default_mjsoul());
    state.validate_actions = validate;
    for (i, event) in events.iter().enumerate() {
        let parsed: MjaiEvent = serde_json::from_value(event.clone()).unwrap();
        state.apply_mjai_event(parsed);
        assert_eq!(state.last_error, None, "event {i}: {event}");
    }
    state
}

fn replay(events: &[Value]) -> GameState {
    apply(events, true)
}

fn actor(event: &Value) -> u8 {
    event["actor"].as_u64().unwrap() as u8
}

/// The legal action of `seat` that the table's `event` is.
fn legal(state: &mut GameState, seat: u8, event: &Value) -> Action {
    state
        .get_observation(seat)
        .legal_actions_method()
        .into_iter()
        .find(|a| {
            let offered: Value = serde_json::from_str(&a.to_mjai()).unwrap();
            offered["type"] == event["type"]
                && ["pai", "target"]
                    .iter()
                    .all(|k| event.get(k).is_none() || offered.get(k) == event.get(k))
        })
        .unwrap_or_else(|| panic!("seat {seat} was not offered {event}"))
}

#[test]
fn event_mode_offers_the_win_and_accepts_every_winner() {
    for ((name, (script, decision, winners)), validate) in cases()
        .into_iter()
        .flat_map(|case| [(case.clone(), false), (case, true)])
    {
        let kan_player = actor(&decision);
        let mut events = script.clone();
        events.push(decision.clone());
        let mut state = apply(&events, validate);
        for seat in 0..4u8 {
            let offered: Vec<ActionType> = state
                .get_observation(seat)
                .legal_actions_method()
                .into_iter()
                .map(|a| a.action_type)
                .collect();
            if winners.contains(&seat) {
                assert!(offered.contains(&ActionType::Ron), "{name}: seat {seat}");
            } else {
                assert!(
                    offered.is_empty(),
                    "{name}: seat {seat} offered {offered:?}"
                );
            }
        }
        // Each later winner's decision point survives the earlier `hora`.
        events.extend(winners.iter().map(|&w| hora(w, kan_player)));
        events.push(json!({"type": "end_kyoku"}));
        apply(&events, validate);
    }
}

/// Seat 3 lets the dealer's 6p go when seat 1 pons it: furiten until its own next
/// discard, whether or not actions are validated.
#[test]
fn passing_a_ron_is_furiten_until_the_next_discard() {
    let (script, _, _) = chankan();
    let pon = script.iter().position(|e| e["type"] == "pon").unwrap();
    let discard = script
        .iter()
        .rposition(|e| e["type"] == "dahai" && actor(e) == 3);
    for validate in [false, true] {
        let state = apply(&script[..=pon], validate);
        assert!(state.players[3].missed_agari_doujun, "validate={validate}");
        let state = apply(&script[..=discard.unwrap()], validate);
        assert!(!state.players[3].missed_agari_doujun, "validate={validate}");
    }
}

#[test]
fn self_play_scores_every_winner() {
    for (name, (script, decision, winners)) in cases() {
        let mover = actor(&decision);
        let mut state = replay(&script);
        let action = legal(&mut state, mover, &decision);
        state.step(&HashMap::from([(mover, action)]));
        assert_eq!(state.last_error, None, "{name}");
        let mut active = state.active_players.clone();
        active.sort();
        assert_eq!(active, winners, "{name}");

        let logged = state.mjai_log.len();
        let wins: HashMap<u8, Action> = winners
            .iter()
            .map(|&w| (w, legal(&mut state, w, &hora(w, mover))))
            .collect();
        state.step(&wins);
        assert_eq!(state.last_error, None, "{name}");
        let horas: Vec<Value> = state.mjai_log[logged..]
            .iter()
            .map(|e| serde_json::from_str::<Value>(e).unwrap())
            .filter(|e| e["type"] == "hora")
            .collect();
        let pairs: Vec<(u8, u8)> = horas
            .iter()
            .map(|h| (actor(h), h["target"].as_u64().unwrap() as u8))
            .collect();
        let expected: Vec<(u8, u8)> = winners.iter().map(|&w| (w, mover)).collect();
        assert_eq!(pairs, expected, "{name}");
        for h in &horas {
            let deltas = h["deltas"].as_array().unwrap();
            assert!(deltas[actor(h) as usize].as_i64().unwrap() > 0, "{name}");
            assert!(deltas[mover as usize].as_i64().unwrap() < 0, "{name}");
        }
    }
}

#[test]
fn self_play_logs_a_robbed_closed_kan_before_the_win() {
    let (script, decision, _) = kokushi_ankan();
    let mut state = replay(&script);
    let ankan = legal(&mut state, 0, &decision);
    state.step(&HashMap::from([(0, ankan)]));
    let last: Value = serde_json::from_str(state.mjai_log.last().unwrap()).unwrap();
    assert_eq!(last["type"], "ankan", "seat 3 must see the kan it may rob");
}

#[test]
fn an_action_outside_the_decision_point_sets_last_error() {
    let (mut script, discard, _) = ron_on_5p(false);
    script.push(discard);
    let mut state = replay(&script);
    let parsed: MjaiEvent = serde_json::from_value(hora(3, 0)).unwrap();
    state.apply_mjai_event(parsed);
    let error = state.last_error.expect("seat 3 cannot win on 5p");
    assert!(error.contains("seat 3"), "{error}");
}

#[test]
fn a_call_must_claim_the_last_discard() {
    let (script, _, _) = chankan();
    let pon = script[4].clone();
    assert_eq!(pon["type"], "pon");
    let mut state = replay(&script[..4]);
    let mut wrong = pon.clone();
    wrong["target"] = json!(2);
    state.apply_mjai_event(serde_json::from_value(wrong).unwrap());
    let error = state.last_error.expect("seat 2 did not discard the 6p");
    assert!(error.contains("seat 1"), "{error}");
}

#[test]
fn a_win_by_an_unknown_seat_does_not_panic() {
    for validate in [false, true] {
        let mut state = GameState::new(1, false, None, 0, GameRule::default_mjsoul());
        state.validate_actions = validate;
        state.apply_mjai_event(serde_json::from_value(hora(4, 0)).unwrap());
        let mut state = GameState3P::new(4, false, None, 0, GameRule::default_mjsoul());
        state.validate_actions = validate;
        state.apply_mjai_event(serde_json::from_value(hora(3, 0)).unwrap());
    }
}

#[test]
fn actions_are_not_checked_unless_validation_is_on() {
    let (mut script, discard, _) = ron_on_5p(false);
    script.push(discard);
    script.push(hora(3, 0));
    apply(&script, false);
}

#[test]
fn start_game_id_may_be_an_integer_or_a_string() {
    for id in [json!(2), json!("2")] {
        let event: MjaiEvent =
            serde_json::from_value(json!({"type": "start_game", "id": id})).unwrap();
        assert!(matches!(event, MjaiEvent::StartGame { id: Some(ref s), .. } if s == "2"));
    }
}

#[test]
fn win_actions_name_their_target_in_mjai() {
    let ron = Action::new(ActionType::Ron, Some(53), vec![], Some(2)).with_target(0);
    let mjai: Value = serde_json::from_str(&ron.to_mjai()).unwrap();
    assert_eq!(mjai, json!({"type": "hora", "actor": 2, "target": 0}));
}

/// Live three-player game: only our hand is known. An opponent's kita still lets us
/// ron the North with kokushi, though its hidden hand holds no North to remove.
#[test]
fn hidden_kita_can_be_ronned() {
    let hidden = vec!["?"; 13];
    let ours: Vec<&str> = "1m 9m 1p 9p 1s 9s E S W P F C C".split(' ').collect();
    let events = [
        json!({"type": "start_game", "id": 1}),
        json!({
            "type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
            "oya": 0, "scores": [35000, 35000, 35000], "dora_marker": "5p",
            "tehais": [hidden.clone(), ours, hidden],
        }),
        tsumo(0, "?"),
        json!({"type": "kita", "actor": 0}),
        hora(1, 0),
    ];
    let mut state = GameState3P::new(4, false, None, 0, GameRule::default_mjsoul());
    state.validate_actions = true;
    for (i, event) in events.iter().enumerate() {
        let parsed: MjaiEvent = serde_json::from_value(event.clone()).unwrap();
        state.apply_mjai_event(parsed);
        assert_eq!(state.last_error, None, "event {i}: {event}");
    }
}
