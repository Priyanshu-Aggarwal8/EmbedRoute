use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("route table must contain at least one route")]
    EmptyRoutes,
    #[error("route '{name}' has no utterances")]
    EmptyUtterances { name: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDefinition {
    pub name: String,
    pub utterances: Vec<String>,
    pub threshold: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub matched: bool,
    pub route: String,
    pub score: f32,
    pub cache_hit: bool,
}
