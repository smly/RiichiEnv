use crate::action::{Action, ActionType};
use crate::parser::tid_to_mjai;
use crate::replay::mjai_replay::FOUR_KAN_DRAW;
use serde_json::Value;

use super::GameState3P;

impl GameState3P {
    pub fn handle_kita(&mut self, pid: u8, act: &Action) {
        let p_idx = pid as usize;

        // Resolve the actual North tile to remove from hand.
        // The action's tile field *should* contain the specific tile ID (120-123),
        // but when tile is None (e.g. the agent sent a generic Kita action without
        // specifying a tile), falling back to 0 would silently corrupt the hand by
        // failing to remove any tile.  Instead, look up a North tile from the hand.
        let tile = match act.tile {
            Some(t) if t / 4 == 30 => t,
            _ if self.players[p_idx].riichi_declared => self
                .drawn_tile
                .expect("a legal kita after riichi must extract the drawn North"),
            _ => self.players[p_idx]
                .hand
                .iter()
                .find(|&&t| t / 4 == 30)
                .copied()
                .unwrap_or_else(|| {
                    act.tile
                        .unwrap_or_else(|| act.consume_tiles.first().copied().unwrap_or(0))
                }),
        };

        // Remove North tile from hand
        if let Some(idx) = self.players[p_idx].hand.iter().position(|&t| t == tile) {
            self.players[p_idx].hand.remove(idx);
        }

        // Add to kita_tiles
        self.players[p_idx].kita_tiles.push(tile);

        // Kita declaration breaks first-turn status (invalidates Tenhou/Chiihou)
        self.is_first_turn = false;

        // Preserve ippatsu through the ron decision, then clear it if kita survives.

        // Log kita event
        if !self.skip_mjai_logging {
            let mut ev = serde_json::Map::new();
            ev.insert("type".to_string(), Value::String("kita".to_string()));
            ev.insert("actor".to_string(), Value::Number(pid.into()));
            ev.insert("pai".to_string(), Value::String(tid_to_mjai(tile)));
            self._push_mjai_event(Value::Object(ev));
        }

        self.abort_on_unclaimed_kita = self.kita_can_abort(self.wall.pending_kan_dora_count == 0);
        if !self.rule.kita_ron_precedes_pending_kan_dora {
            self.reveal_pending_kan_doras();
        }

        // Check other players for chankan-style ron on kita
        let (chankan_ronners, shape_only) = self._kita_ron_candidates(pid, tile);
        for &i in &chankan_ronners {
            self.current_claims.entry(i).or_default().push(Action::new(
                ActionType::Ron,
                Some(tile),
                vec![],
                Some(i),
            ));
        }
        // Like a normal discard, a completed shape without a yaku causes
        // temporary furiten even though Ron is not offered.
        for &i in &shape_only {
            self.players[i as usize].missed_agari_doujun = true;
        }

        if !chankan_ronners.is_empty() {
            // Offer ron to opponents (chankan-style)
            self.phase = crate::action::Phase::WaitResponse;
            self.active_players = chankan_ronners;
            self.last_discard = Some((pid, tile));
            // Store kita as pending kan for resolution
            self.pending_kan = Some((pid, act.clone()));
        } else {
            self.finish_unclaimed_kita(pid);
        }
    }

    pub fn get_kita_legal_actions(&self, pid: u8) -> Vec<Action> {
        // Must have a drawn tile (it's player's turn to act)
        if self.drawn_tile.is_none() {
            return Vec::new();
        }

        // Must have tiles left in wall (enough for rinshan draw)
        if self.wall.drawable_count == 0 {
            return Vec::new();
        }

        let p_idx = pid as usize;
        // A riichi declaration must be followed by its tenpai-preserving
        // discard. Once accepted, only the newly drawn North may be extracted.
        if self.players[p_idx].riichi_stage {
            return Vec::new();
        }
        let mut actions = Vec::new();

        // Find North tiles (type 30, IDs 120-123) in hand
        for &tile in &self.players[p_idx].hand {
            if tile / 4 == 30
                && (!self.players[p_idx].riichi_declared || Some(tile) == self.drawn_tile)
            {
                // North wind
                actions.push(Action::new(ActionType::Kita, Some(tile), vec![], Some(pid)));
            }
        }

        actions
    }

    pub(crate) fn kita_can_abort(&self, no_pending_indicator: bool) -> bool {
        self.rule.kita_after_fourth_kan_aborts
            && no_pending_indicator
            && self.abortive_draw_reason() == Some(FOUR_KAN_DRAW)
    }

    pub(super) fn finish_unclaimed_kita(&mut self, pid: u8) {
        for player in &mut self.players {
            player.ippatsu_cycle = false;
        }
        if std::mem::take(&mut self.abort_on_unclaimed_kita) {
            self._trigger_ryukyoku(FOUR_KAN_DRAW);
        } else {
            self.resolve_kita_rinshan(pid);
        }
    }

    pub fn resolve_kita_rinshan(&mut self, pid: u8) {
        let p_idx = pid as usize;

        if self.wall.drawable_count > 0 {
            // Reveal any pending kan dora (e.g. from a prior kakan/daiminkan)
            self.reveal_pending_kan_doras();

            // Draw from rinshan (dead wall front via remove(0)).
            let t = self
                .wall
                .draw_rinshan_tile()
                .expect("rinshan draw failed despite drawable_count > 0");
            self.players[p_idx].hand.push(t);
            self.drawn_tile = Some(t);
            self.wall.rinshan_draw_count += 1;
            self.is_rinshan_flag = true;

            // NO new dora indicator for kita (confirmed Tenhou rule)

            if !self.skip_mjai_logging {
                let mut t_ev = serde_json::Map::new();
                t_ev.insert("type".to_string(), Value::String("tsumo".to_string()));
                t_ev.insert("actor".to_string(), Value::Number(pid.into()));
                t_ev.insert("pai".to_string(), Value::String(tid_to_mjai(t)));
                self._push_mjai_event(Value::Object(t_ev));
            }

            self.phase = crate::action::Phase::WaitAct;
            self.active_players = vec![pid];
        }
    }
}
