use crate::config::NormPoint;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Safe, coin-only Garage meta-actions (zero ads, zero real-money purchases).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MetaAction {
    PlayNow,
    UpgradeEngine,
    UpgradeSuspension,
    UpgradeTires,
    UpgradeSpecial,
    NextStage,
    PrevStage,
    NextVehicle,
    PrevVehicle,
}

impl MetaAction {
    pub const ALL: [MetaAction; 9] = [
        MetaAction::PlayNow,
        MetaAction::UpgradeEngine,
        MetaAction::UpgradeSuspension,
        MetaAction::UpgradeTires,
        MetaAction::UpgradeSpecial,
        MetaAction::NextStage,
        MetaAction::PrevStage,
        MetaAction::NextVehicle,
        MetaAction::PrevVehicle,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MetaAction::PlayNow => "PLAY_NOW",
            MetaAction::UpgradeEngine => "UPGRADE_ENGINE",
            MetaAction::UpgradeSuspension => "UPGRADE_SUSPENSION",
            MetaAction::UpgradeTires => "UPGRADE_TIRES",
            MetaAction::UpgradeSpecial => "UPGRADE_SPECIAL",
            MetaAction::NextStage => "NEXT_STAGE",
            MetaAction::PrevStage => "PREV_STAGE",
            MetaAction::NextVehicle => "NEXT_VEHICLE",
            MetaAction::PrevVehicle => "PREV_VEHICLE",
        }
    }

    /// Normalized Garage tab/card tap coordinates for 1600x900 landscape HCR1.
    pub fn tab_point(self) -> Option<NormPoint> {
        match self {
            MetaAction::PlayNow => None,
            MetaAction::UpgradeEngine
            | MetaAction::UpgradeSuspension
            | MetaAction::UpgradeTires
            | MetaAction::UpgradeSpecial => Some(NormPoint { x: 0.64, y: 0.68 }), // TUNE tab
            MetaAction::NextStage | MetaAction::PrevStage => Some(NormPoint { x: 0.36, y: 0.68 }), // STAGE tab
            MetaAction::NextVehicle | MetaAction::PrevVehicle => Some(NormPoint { x: 0.50, y: 0.68 }), // VEHICLE tab
        }
    }

    /// Target card/arrow coordinate inside the active tab (never inside any forbidden ad/IAP zone).
    pub fn action_point(self) -> Option<NormPoint> {
        match self {
            MetaAction::PlayNow => None,
            MetaAction::UpgradeEngine => Some(NormPoint { x: 0.24, y: 0.42 }),
            MetaAction::UpgradeSuspension => Some(NormPoint { x: 0.41, y: 0.42 }),
            MetaAction::UpgradeTires => Some(NormPoint { x: 0.59, y: 0.42 }),
            MetaAction::UpgradeSpecial => Some(NormPoint { x: 0.76, y: 0.42 }),
            MetaAction::NextStage | MetaAction::NextVehicle => Some(NormPoint { x: 0.84, y: 0.40 }),
            MetaAction::PrevStage | MetaAction::PrevVehicle => Some(NormPoint { x: 0.16, y: 0.40 }),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActionStats {
    pub tries: u32,
    pub total_value: f32,
    pub last_used_ep: u32,
}

impl ActionStats {
    pub fn mean(&self) -> f32 {
        if self.tries == 0 {
            0.0
        } else {
            self.total_value / self.tries as f32
        }
    }
}

/// Per-(vehicle, stage) performance tracking so the meta-agent learns what actually pays best.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComboStats {
    pub runs: u32,
    pub best_distance_m: u32,
    pub total_coins: u64,
    pub total_diamonds: u64,
    #[serde(default)]
    pub total_duration_s: f32,
}

impl ComboStats {
    pub fn coins_per_min(&self) -> f32 {
        if self.total_duration_s <= 1.0 {
            0.0
        } else {
            (self.total_coins as f32) / (self.total_duration_s / 60.0)
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpgradeLevels {
    #[serde(default)]
    pub engine: u8,
    #[serde(default)]
    pub suspension: u8,
    #[serde(default)]
    pub tires: u8,
    #[serde(default)]
    pub special: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogItem {
    pub name: String,
    pub cost: Option<u32>,
    #[serde(default)]
    pub unlocked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgrades: Option<UpgradeLevels>,
}

/// Persistent progression table (`catalog.json`) tracking all allowed HCR1 vehicles, stages,
/// unlock costs, unlocked flags, and per-vehicle upgrade levels.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GameCatalog {
    #[serde(default, rename = "_comment", skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
    #[serde(default)]
    pub vehicles: Vec<CatalogItem>,
    #[serde(default)]
    pub stages: Vec<CatalogItem>,
}

impl GameCatalog {
    pub fn load_or_default(path: &Path) -> Self {
        if path.exists() {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(c) = serde_json::from_str::<GameCatalog>(&raw) {
                    return c;
                }
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(path, json)
    }

    pub fn unlocked_vehicle_count(&self) -> usize {
        self.vehicles.iter().filter(|v| v.unlocked).count()
    }

    pub fn unlocked_stage_count(&self) -> usize {
        self.stages.iter().filter(|s| s.unlocked).count()
    }

    pub fn cheapest_locked_vehicle(&self) -> Option<&CatalogItem> {
        self.vehicles
            .iter()
            .filter(|v| !v.unlocked && v.cost.is_some())
            .min_by_key(|v| v.cost.unwrap_or(u32::MAX))
    }

    pub fn cheapest_locked_stage(&self) -> Option<&CatalogItem> {
        self.stages
            .iter()
            .filter(|s| !s.unlocked && s.cost.is_some())
            .min_by_key(|s| s.cost.unwrap_or(u32::MAX))
    }

    pub fn next_affordable_vehicle(&self, coins: u32) -> Option<&CatalogItem> {
        self.cheapest_locked_vehicle()
            .filter(|v| v.cost.is_some_and(|c| coins >= c))
    }

    pub fn next_affordable_stage(&self, coins: u32) -> Option<&CatalogItem> {
        self.cheapest_locked_stage()
            .filter(|s| s.cost.is_some_and(|c| coins >= c))
    }

    /// Increments the matching upgrade level for the given vehicle index when OCR verifies a coin drop.
    pub fn record_upgrade(&mut self, vehicle_idx: usize, action: MetaAction) -> bool {
        let Some(v) = self.vehicles.get_mut(vehicle_idx) else {
            return false;
        };
        let up = v.upgrades.get_or_insert_with(UpgradeLevels::default);
        match action {
            MetaAction::UpgradeEngine => up.engine = up.engine.saturating_add(1),
            MetaAction::UpgradeSuspension => up.suspension = up.suspension.saturating_add(1),
            MetaAction::UpgradeTires => up.tires = up.tires.saturating_add(1),
            MetaAction::UpgradeSpecial => up.special = up.special.saturating_add(1),
            _ => return false,
        }
        true
    }

    /// Updates a stage's known unlock state (and optional OCR-observed cost) by fuzzy case-insensitive match.
    pub fn mark_stage_unlocked(&mut self, title: &str, observed_cost: Option<u32>) -> bool {
        let needle = title.trim().to_ascii_lowercase();
        if needle.len() < 3 {
            return false;
        }
        for s in &mut self.stages {
            let name = s.name.to_ascii_lowercase();
            if needle.contains(&name) || name.contains(&needle) {
                let mut changed = false;
                if !s.unlocked {
                    s.unlocked = true;
                    changed = true;
                }
                if let Some(c) = observed_cost {
                    if s.cost != Some(c) {
                        s.cost = Some(c);
                        changed = true;
                    }
                }
                return changed;
            }
        }
        false
    }

    pub fn summary_line(&self, coins: Option<u32>) -> String {
        let next_v = match (coins, self.cheapest_locked_vehicle()) {
            (Some(c), Some(v)) if v.cost.is_some_and(|p| c >= p) => {
                format!("READY: {} ({})", v.name, v.cost.unwrap_or(0))
            }
            (_, Some(v)) => format!("{} ({})", v.name, v.cost.unwrap_or(0)),
            _ => "all".to_string(),
        };
        let next_s = match (coins, self.cheapest_locked_stage()) {
            (Some(c), Some(s)) if s.cost.is_some_and(|p| c >= p) => {
                format!("READY: {} ({})", s.name, s.cost.unwrap_or(0))
            }
            (_, Some(s)) => format!("{} ({})", s.name, s.cost.unwrap_or(0)),
            _ => "all".to_string(),
        };
        format!(
            "catalog: {}/{} vehicles, {}/{} stages unlocked | next car: {next_v} | next map: {next_s}",
            self.unlocked_vehicle_count(),
            self.vehicles.len(),
            self.unlocked_stage_count(),
            self.stages.len()
        )
    }
}

/// High-level UCB1 + anti-stagnation meta-strategy agent.
/// Balances exploiting high-reward strategies with periodically trying new upgrades, maps, and vehicles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaAgent {
    pub total_decisions: u32,
    pub episode_counter: u32,
    /// Exploration constant (higher = tries different maps/upgrades/vehicles more eagerly).
    pub ucb_c: f32,
    /// Extra novelty bonus per episode since an action was last attempted (prevents lock-in).
    pub staleness_bonus: f32,
    pub stats: HashMap<String, ActionStats>,
    /// Tracks approximate (vehicle, stage) focus visits to encourage variety.
    pub vehicle_cursor: i32,
    pub stage_cursor: i32,
    pub combo_runs: HashMap<String, u32>,
    #[serde(default)]
    pub combo_perf: HashMap<String, ComboStats>,
}

impl Default for MetaAgent {
    fn default() -> Self {
        Self {
            total_decisions: 0,
            episode_counter: 0,
            ucb_c: 1.4,
            staleness_bonus: 0.12,
            stats: HashMap::new(),
            vehicle_cursor: 0,
            stage_cursor: 0,
            combo_runs: HashMap::new(),
            combo_perf: HashMap::new(),
        }
    }
}

impl MetaAgent {
    pub fn load_or_default(path: &Path) -> Self {
        if path.exists() {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(m) = serde_json::from_str::<MetaAgent>(&raw) {
                    return m;
                }
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(path, json)
    }

    /// Picks the next between-episode strategy using UCB1 + staleness bonus + small epsilon.
    #[cfg(test)]
    pub fn select_action(&mut self) -> MetaAction {
        let mut rng = rand::thread_rng();
        let epsilon = 0.15f32;

        // First ensure every action gets tried at least once before exploiting.
        for action in MetaAction::ALL {
            let key = action.label();
            if self.stats.get(key).map_or(0, |s| s.tries) == 0 {
                self.note_selected(action);
                return action;
            }
        }

        if rng.gen::<f32>() < epsilon {
            let idx = rng.gen_range(0..MetaAction::ALL.len());
            let action = MetaAction::ALL[idx];
            self.note_selected(action);
            return action;
        }

        let ln_n = (self.total_decisions.max(2) as f32).ln();
        let mut best = MetaAction::PlayNow;
        let mut best_score = f32::NEG_INFINITY;
        for action in MetaAction::ALL {
            let st = self.stats.get(action.label()).cloned().unwrap_or_default();
            let explore = self.ucb_c * (ln_n / st.tries.max(1) as f32).sqrt();
            let stale_eps = self.episode_counter.saturating_sub(st.last_used_ep) as f32;
            let score = st.mean() + explore + stale_eps * self.staleness_bonus;
            if score > best_score {
                best_score = score;
                best = action;
            }
        }

        self.note_selected(best);
        best
    }

    fn note_selected(&mut self, action: MetaAction) {
        self.total_decisions += 1;
        let combo_key = format!("v{}_s{}", self.vehicle_cursor, self.stage_cursor);
        *self.combo_runs.entry(combo_key).or_insert(0) += 1;
        let entry = self
            .stats
            .entry(action.label().to_string())
            .or_default();
        entry.last_used_ep = self.episode_counter;
    }

    /// Only advance the cursor when an actual vehicle/stage switch happened (never on skipped taps).
    pub fn record_cursor_move(&mut self, action: MetaAction) {
        match action {
            MetaAction::NextStage => self.stage_cursor += 1,
            MetaAction::PrevStage => self.stage_cursor = (self.stage_cursor - 1).max(0),
            MetaAction::NextVehicle => self.vehicle_cursor += 1,
            MetaAction::PrevVehicle => self.vehicle_cursor = (self.vehicle_cursor - 1).max(0),
            _ => {}
        }
    }

    /// Catalog-aware action selector: steers toward unlocking a new stage/vehicle when affordable,
    /// avoids wasting taps on locked carousels when only 1 item is unlocked and none are affordable,
    /// and otherwise falls back to standard UCB1 + anti-stagnation selection.
    pub fn select_action_with_catalog(&mut self, coins: Option<u32>, catalog: &GameCatalog) -> MetaAction {
        let can_browse_stages = catalog.stages.is_empty()
            || catalog.unlocked_stage_count() > 1
            || coins.is_some_and(|c| catalog.next_affordable_stage(c).is_some());
        let can_browse_vehicles = catalog.vehicles.is_empty()
            || catalog.unlocked_vehicle_count() > 1
            || coins.is_some_and(|c| catalog.next_affordable_vehicle(c).is_some());

        if let Some(c) = coins {
            // Bias toward trying to unlock an affordable stage or vehicle every 3rd decision.
            if self.total_decisions % 3 == 0 {
                if catalog.next_affordable_stage(c).is_some() {
                    let act = MetaAction::NextStage;
                    self.note_selected(act);
                    return act;
                }
                if catalog.next_affordable_vehicle(c).is_some() {
                    let act = MetaAction::NextVehicle;
                    self.note_selected(act);
                    return act;
                }
            }
        }

        // Filter out locked-carousel browsing when we only own 1 map/car and can't afford another yet.
        let mut allowed: Vec<MetaAction> = MetaAction::ALL
            .iter()
            .copied()
            .filter(|a| match a {
                MetaAction::NextStage | MetaAction::PrevStage => can_browse_stages,
                MetaAction::NextVehicle | MetaAction::PrevVehicle => can_browse_vehicles,
                _ => true,
            })
            .collect();
        if allowed.is_empty() {
            allowed.push(MetaAction::PlayNow);
        }

        // Ensure every allowed action is tried at least once.
        for &action in &allowed {
            if self.stats.get(action.label()).map_or(0, |s| s.tries) == 0 {
                self.note_selected(action);
                return action;
            }
        }

        let mut rng = rand::thread_rng();
        if rng.gen::<f32>() < 0.15 {
            let action = allowed[rng.gen_range(0..allowed.len())];
            self.note_selected(action);
            return action;
        }

        let ln_n = (self.total_decisions.max(2) as f32).ln();
        let mut best = allowed[0];
        let mut best_score = f32::NEG_INFINITY;
        for &action in &allowed {
            let st = self.stats.get(action.label()).cloned().unwrap_or_default();
            let explore = self.ucb_c * (ln_n / st.tries.max(1) as f32).sqrt();
            let stale_eps = self.episode_counter.saturating_sub(st.last_used_ep) as f32;
            let score = st.mean() + explore + stale_eps * self.staleness_bonus;
            if score > best_score {
                best_score = score;
                best = action;
            }
        }
        self.note_selected(best);
        best
    }

    /// Returns how many episodes have been recorded on the currently active (vehicle, stage) combo.
    pub fn current_combo_runs(&self) -> u32 {
        self.combo_perf
            .get(&self.current_combo())
            .map_or(0, |cs| cs.runs)
    }

    /// Returns the (combo_key, coins_per_min, best_distance_m) with the highest observed coin rate.
    pub fn best_earning_combo(&self) -> Option<(String, f32, u32)> {
        self.combo_perf
            .iter()
            .filter(|(_, cs)| cs.total_duration_s > 1.0 && cs.total_coins > 0)
            .map(|(k, cs)| (k.clone(), cs.coins_per_min(), cs.best_distance_m))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// Records real post-run distance/coins/diamonds/duration for the active (vehicle, stage) combo.
    pub fn record_run_stats(
        &mut self,
        distance_m: Option<u32>,
        coins: Option<u32>,
        diamonds: Option<u32>,
        duration_s: f32,
    ) {
        let key = self.current_combo();
        let cs = self.combo_perf.entry(key).or_default();
        cs.runs += 1;
        cs.total_duration_s += duration_s.max(0.0);
        if let Some(d) = distance_m {
            if d > cs.best_distance_m {
                cs.best_distance_m = d;
            }
        }
        if let Some(c) = coins {
            cs.total_coins += c as u64;
        }
        if let Some(g) = diamonds {
            cs.total_diamonds += g as u64;
        }
    }

    /// Updates value estimate for a meta-action after the resulting episode finishes.
    pub fn update(&mut self, action: MetaAction, episode_score: f32) {
        self.episode_counter += 1;
        let entry = self
            .stats
            .entry(action.label().to_string())
            .or_default();
        entry.tries += 1;
        entry.total_value += episode_score;
        entry.last_used_ep = self.episode_counter;
    }

    pub fn current_combo(&self) -> String {
        format!("v{}_s{}", self.vehicle_cursor, self.stage_cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explores_all_actions_before_repeating() {
        let mut m = MetaAgent::default();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..MetaAction::ALL.len() {
            let a = m.select_action();
            assert!(seen.insert(a.label()), "repeated {} too early", a.label());
            m.update(a, 1.0);
        }
        assert_eq!(seen.len(), MetaAction::ALL.len());
    }

    #[test]
    fn staleness_bonus_prevents_permanent_lock_in() {
        let mut m = MetaAgent::default();
        m.ucb_c = 0.0;
        m.staleness_bonus = 0.5;
        for a in MetaAction::ALL {
            m.stats.insert(
                a.label().to_string(),
                ActionStats {
                    tries: 5,
                    total_value: if a == MetaAction::PlayNow { 20.0 } else { 5.0 },
                    last_used_ep: if a == MetaAction::PlayNow { 10 } else { 0 },
                },
            );
        }
        m.episode_counter = 10;
        m.total_decisions = 45;
        // Over many steps, staleness (10 * 0.5 = +5.0) should outscore PlayNow's mean advantage (+3.0).
        let mut picked_non_play = false;
        for _ in 0..10 {
            if m.select_action() != MetaAction::PlayNow {
                picked_non_play = true;
                break;
            }
        }
        assert!(picked_non_play);
    }

    #[test]
    fn saves_and_reloads_meta_state() {
        let path = std::env::temp_dir().join("hcr_meta_test_state.json");
        let mut m = MetaAgent::default();
        let a = m.select_action();
        m.update(a, 3.5);
        m.save(&path).unwrap();
        let loaded = MetaAgent::load_or_default(&path);
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.episode_counter, 1);
        assert_eq!(loaded.total_decisions, 1);
    }

    #[test]
    fn catalog_tracks_affordability_and_upgrades() {
        let mut cat = GameCatalog {
            comment: None,
            vehicles: vec![
                CatalogItem {
                    name: "Hill Climber".to_string(),
                    cost: Some(0),
                    unlocked: true,
                    upgrades: Some(UpgradeLevels { engine: 1, suspension: 2, tires: 2, special: 1 }),
                },
                CatalogItem {
                    name: "Motocross Bike".to_string(),
                    cost: Some(75000),
                    unlocked: false,
                    upgrades: None,
                },
            ],
            stages: vec![
                CatalogItem { name: "Countryside".to_string(), cost: Some(0), unlocked: true, upgrades: None },
                CatalogItem { name: "Desert".to_string(), cost: Some(35000), unlocked: false, upgrades: None },
            ],
        };
        assert!(cat.next_affordable_stage(5000).is_none());
        assert_eq!(cat.next_affordable_stage(40000).unwrap().name, "Desert");
        assert!(cat.next_affordable_vehicle(50000).is_none());
        assert_eq!(cat.next_affordable_vehicle(80000).unwrap().name, "Motocross Bike");
        assert!(cat.record_upgrade(0, MetaAction::UpgradeEngine));
        assert_eq!(cat.vehicles[0].upgrades.as_ref().unwrap().engine, 2);
        assert!(cat.mark_stage_unlocked("Desert", Some(35000)));
        assert_eq!(cat.unlocked_stage_count(), 2);
    }

    #[test]
    fn tracks_coins_per_min_and_steers_toward_affordable_unlock() {
        let mut m = MetaAgent::default();
        m.record_run_stats(Some(300), Some(1800), Some(3), 60.0);
        let (combo, cpm, best_d) = m.best_earning_combo().unwrap();
        assert_eq!(combo, "v0_s0");
        assert!((cpm - 1800.0).abs() < 1.0);
        assert_eq!(best_d, 300);

        let cat = GameCatalog {
            comment: None,
            vehicles: vec![],
            stages: vec![
                CatalogItem { name: "Countryside".to_string(), cost: Some(0), unlocked: true, upgrades: None },
                CatalogItem { name: "Desert".to_string(), cost: Some(35000), unlocked: false, upgrades: None },
            ],
        };
        assert_eq!(m.select_action_with_catalog(Some(40000), &cat), MetaAction::NextStage);

        // When broke (coins=5000) and only 1 stage is unlocked, never waste a tap on locked stage browsing.
        let mut m2 = MetaAgent::default();
        for _ in 0..10 {
            let a = m2.select_action_with_catalog(Some(5000), &cat);
            assert!(!matches!(a, MetaAction::NextStage | MetaAction::PrevStage));
            m2.update(a, 1.0);
        }
    }
}
