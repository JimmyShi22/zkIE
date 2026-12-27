use super::*;
use crate::config::q12_config;
#[test]
fn cached_static_roots_remain_bound_to_configuration() {
    let params = Parameters {
        version: 1,
        num_variables: 9,
        security_bits: 32,
        pow_bits: 10,
    };
    let m = LayerNormComponent::new(vec![0; 768], vec![0; 768], params, q12_config(), 2).unwrap();
    let mut c = m.commit_static().unwrap();
    assert!(m.static_roots.lock().unwrap().is_some());
    m.check(&c).unwrap();
    let key = c.roots.keys().next().unwrap().clone();
    c.roots.remove(&key);
    assert!(m.check(&c).is_err());
    let mut matching =
        LayerNormComponent::new(vec![0; 768], vec![0; 768], params, q12_config(), 2).unwrap();
    matching.inherit_execution_resources(&m);
    assert!(std::sync::Arc::ptr_eq(
        &matching.static_roots,
        &m.static_roots
    ));
    let mut gamma = vec![0; 768];
    gamma[0] = 1;
    let mut other = LayerNormComponent::new(gamma, vec![0; 768], params, q12_config(), 2).unwrap();
    other.inherit_execution_resources(&m);
    assert!(!std::sync::Arc::ptr_eq(
        &other.static_roots,
        &m.static_roots
    ));
}
