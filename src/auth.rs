use axum::extract::Request;
use axum::http::header::AUTHORIZATION;
use axum::middleware::Next;
use axum::response::Response;
use subtle::ConstantTimeEq;

use crate::error::VoxError;

#[derive(Clone, Debug, Default)]
pub struct AuthConfig {
    /// When `Some`, every API request (except `/healthz` and `/readyz`) must present
    /// `Authorization: Bearer <token>`.
    pub bearer_token: Option<String>,
}

impl AuthConfig {
    pub fn verify_header(&self, header_val: Option<&str>) -> bool {
        let Some(expected) = self.bearer_token.as_deref() else {
            return true;
        };
        let Some(val) = header_val else {
            return false;
        };
        let Some(presented) = val.strip_prefix("Bearer ") else {
            return false;
        };
        presented.as_bytes().ct_eq(expected.as_bytes()).into()
    }
}

pub async fn require_bearer_auth(
    axum::extract::State(auth): axum::extract::State<AuthConfig>,
    req: Request,
    next: Next,
) -> Result<Response, VoxError> {
    let header_val = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok());

    if !auth.verify_header(header_val) {
        return Err(VoxError::Unauthorized(
            "missing or invalid bearer token".to_string(),
        ));
    }
    Ok(next.run(req).await)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_bearer_token_in_constant_time() {
        let auth = AuthConfig {
            bearer_token: Some("secret-token-123".to_string()),
        };
        assert!(auth.verify_header(Some("Bearer secret-token-123")));
        assert!(!auth.verify_header(Some("Bearer wrong")));
        assert!(!auth.verify_header(Some("Basic secret-token-123")));
        assert!(!auth.verify_header(None));
    }

    #[test]
    fn allows_requests_when_auth_disabled() {
        let auth = AuthConfig { bearer_token: None };
        assert!(auth.verify_header(None));
    }
}
