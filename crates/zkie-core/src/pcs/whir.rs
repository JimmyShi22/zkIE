//! Replaceable WHIR/Goldilocks backend. Security parameters must be selected
//! explicitly; this component has not received a production security audit.
pub mod batch;
pub mod deferred;
mod grinding;
pub mod layout;

use crate::{OpeningVerifier, Transcript};
use p3_challenger::{CanObserve, CanSample};
use p3_commit::MultilinearPcs;
use p3_dft::Radix2DFTSmallBatch;
use p3_field::{extension::BinomialExtensionField, ExtensionField, Field, TwoAdicField};
use p3_goldilocks::{Goldilocks, Poseidon2Goldilocks};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_sumcheck::layout::{Layout as _, SuffixProver, Table};
use p3_sumcheck::{
    OpeningBatch, OpeningProtocol, PointSchedule, PrescribedPointPcs, TableShape, TableSpec,
};
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use p3_whir::fiat_shamir::domain_separator::DomainSeparator;
use p3_whir::parameters::{FoldingFactor, ProtocolParameters, SecurityAssumption, WhirConfig};
use p3_whir::pcs::prover::WhirProver;
use rand::{rngs::SmallRng, SeedableRng};
use std::sync::Arc;

/// Shared PCS worker pool; excluded from statement and proof identities.
pub type ExecutionPool = Arc<rayon::ThreadPool>;

pub type Scalar = Goldilocks;

/// Goldilocks arithmetic and canonical encoding for the Core sumcheck.
pub struct GoldilocksSumcheckField;
impl crate::protocols::sumcheck::sumcheck::Field for GoldilocksSumcheckField {
    type Element = Scalar;
    fn zero() -> Scalar {
        Scalar::new(0)
    }
    fn add(a: &Scalar, b: &Scalar) -> Scalar {
        *a + *b
    }
    fn sub(a: &Scalar, b: &Scalar) -> Scalar {
        *a - *b
    }
    fn mul(a: &Scalar, b: &Scalar) -> Scalar {
        *a * *b
    }
    fn encode(value: &Scalar) -> Vec<u8> {
        use p3_field::PrimeField64;
        value.as_canonical_u64().to_le_bytes().to_vec()
    }
}

impl crate::protocols::sumcheck::product_sumcheck::ProductField for GoldilocksSumcheckField {
    fn inverse_two() -> Scalar {
        Scalar::new(2).inverse()
    }
}
impl crate::protocols::sumcheck::mul_reduction::CubicField for GoldilocksSumcheckField {
    fn inverse_six() -> Scalar {
        Scalar::new(6).inverse()
    }
}
type Ext = BinomialExtensionField<Scalar, 2>;
type Perm = Poseidon2Goldilocks<16>;
type Challenger = grinding::MeasuredChallenger;
type Packed = <Scalar as Field>::Packing;
type Hash = PaddingFreeSponge<Perm, 16, 8, 8>;
type Compress = TruncatedPermutation<Perm, 2, 8, 16>;
type Mmcs = MerkleTreeMmcs<Packed, Packed, Hash, Compress, 2, 8>;
type Layout = SuffixProver<Scalar, Ext>;
type Pcs = WhirProver<Ext, Scalar, Radix2DFTSmallBatch<Scalar>, Mmcs, Challenger, Layout>;
type RawCommitment = <Pcs as MultilinearPcs<Ext, Challenger>>::Commitment;
type RawData = <Pcs as MultilinearPcs<Ext, Challenger>>::ProverData;
type RawProof = <Pcs as MultilinearPcs<Ext, Challenger>>::Proof;

/// Explicit version and parameters. Values used for testing are not a security
/// recommendation; verifier must select the exact expected configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Parameters {
    pub version: u32,
    pub num_variables: usize,
    pub security_bits: usize,
    pub pow_bits: usize,
}
#[derive(Debug, Eq, PartialEq)]
pub enum Error {
    UnsupportedVersion,
    InvalidParameters,
    MissingExecutionResources,
    InvalidShape,
    ContextMismatch,
    UnboundCommitment,
    OpeningRejected,
    ValueMismatch,
}
#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Commitment(RawCommitment, Option<batch::View>);
/// Cloning shares immutable committed data. The consuming backend receives an
/// owned copy only at a native opening boundary when another owner still exists.
#[derive(Clone)]
pub struct ProverData {
    data: Arc<RawData>,
    commitment: RawCommitment,
    variables: usize,
    view: Option<batch::View>,
    logical_source: Option<(Vec<u8>, u32)>,
}
#[cfg(feature = "research-test-hooks")]
impl ProverData {
    /// Research-only baseline for measuring the former eager clone behavior.
    pub fn research_eager_clone(&self) -> Self {
        Self {
            data: Arc::new((*self.data).clone()),
            commitment: self.commitment.clone(),
            variables: self.variables,
            view: self.view.clone(),
            logical_source: self.logical_source.clone(),
        }
    }
}
pub use deferred::Opening;
#[derive(Clone)]
pub struct Backend {
    pool: Option<ExecutionPool>,
    pcs: Arc<Pcs>,
    permutation: Perm,
    protocol: OpeningProtocol,
    params: Parameters,
    binding: Vec<u8>,
}
pub struct Context {
    challenger: Challenger,
    params: Parameters,
    binding: Vec<u8>,
    bound_commitments: Vec<Commitment>,
    runtime: Option<Arc<dyn deferred::Runtime>>,
    pending: Vec<deferred::Pending>,
    next_opening: u64,
    fault: bool,
}

// Length framing is required: arbitrary byte labels/messages become injective
// sequences of field elements, using <=7 bytes per limb (< Goldilocks prime).
fn absorb_bytes(ch: &mut Challenger, bytes: &[u8]) {
    ch.observe(Scalar::new(bytes.len() as u64));
    for chunk in bytes.chunks(7) {
        let mut limb = [0_u8; 8];
        limb[..chunk.len()].copy_from_slice(chunk);
        ch.observe(Scalar::new(u64::from_le_bytes(limb)));
    }
}
impl Transcript for Context {
    type Challenge = Scalar;
    fn append(&mut self, label: &[u8], message: &[u8]) {
        self.flush_openings(&format!("append/{}", String::from_utf8_lossy(label)));
        self.challenger.observe(Scalar::new(1));
        absorb_bytes(&mut self.challenger, label);
        absorb_bytes(&mut self.challenger, message);
    }
    fn challenge(&mut self, label: &[u8]) -> Scalar {
        self.flush_openings(&format!("challenge/{}", String::from_utf8_lossy(label)));
        // Distinct operation tag prevents append/challenge framing ambiguity.
        self.challenger.observe(Scalar::new(2));
        absorb_bytes(&mut self.challenger, label);
        self.challenger.sample()
    }
}

/// Research-only audit of constructor parameters, including derived PCS domains.
/// No execution, numerical or transcript settings are changed by this observer.
#[cfg(feature = "research-test-hooks")]
static PARAMETER_AUDIT: std::sync::Mutex<Vec<Parameters>> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "research-test-hooks")]
pub fn research_parameter_audit() -> Vec<Parameters> {
    PARAMETER_AUDIT.lock().expect("PCS parameter audit").clone()
}

/// Allocation-free backend domain/PoW diagnostics. Peak process memory is larger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParameterCapacity {
    pub variables: usize,
    pub fft_variables: usize,
    pub required_pow_bits: usize,
    pub raw_field_bytes: usize,
}
impl Backend {
    fn checked_config(params: Parameters) -> Result<WhirConfig<Ext, Scalar, Challenger>, Error> {
        if params.version != 1 {
            return Err(Error::UnsupportedVersion);
        }
        let variable_bits =
            u32::try_from(params.num_variables).map_err(|_| Error::InvalidParameters)?;
        1_usize
            .checked_shl(variable_bits)
            .ok_or(Error::InvalidParameters)?;
        let folding = FoldingFactor::Constant(5);
        let (rounds, _) = folding
            .compute_number_of_rounds(params.num_variables)
            .map_err(|_| Error::InvalidParameters)?;
        let mut rate = 1;
        let mut rates = Vec::with_capacity(rounds);
        for round in 0..rounds {
            rate += folding.at_round(round) - 1;
            rates.push(rate);
        }
        let p = ProtocolParameters {
            security_level: params.security_bits,
            pow_bits: params.pow_bits,
            folding_factor: folding.clone(),
            soundness_type: SecurityAssumption::CapacityBound,
            starting_log_inv_rate: 1,
            round_log_inv_rates: rates,
        };
        let config = WhirConfig::<Ext, Scalar, Challenger>::new(params.num_variables, p).map_err(
            |error| {
                #[cfg(feature = "research-test-hooks")]
                eprintln!("whir_configuration_rejected parameters={params:?} error={error:?}");
                #[cfg(not(feature = "research-test-hooks"))]
                let _ = error;
                Error::InvalidParameters
            },
        )?;
        let fft_bits = config.max_fft_size();
        if fft_bits > Scalar::TWO_ADICITY {
            return Err(Error::InvalidParameters);
        }
        let elements = 1usize
            .checked_shl(variable_bits)
            .ok_or(Error::InvalidParameters)?;
        if elements
            .checked_mul(std::mem::size_of::<Scalar>())
            .filter(|n| *n <= isize::MAX as usize)
            .is_none()
        {
            return Err(Error::InvalidParameters);
        }
        Ok(config)
    }
    /// Validate the real WHIR configuration without allocating FFT tables or witnesses.
    /// This reports domain capacity, not a machine-memory admission decision.
    pub fn parameter_capacity(params: Parameters) -> Result<ParameterCapacity, Error> {
        let config = Self::checked_config(params)?;
        Ok(ParameterCapacity {
            variables: params.num_variables,
            fft_variables: config.max_fft_size(),
            required_pow_bits: config.max_pow_bits(),
            raw_field_bytes: (1usize << params.num_variables) * std::mem::size_of::<Scalar>(),
        })
    }
    /// Research-only derived PoW fields from the exact backend constructor.
    /// These are configured difficulties, not measured grinding durations.
    #[cfg(feature = "research-test-hooks")]
    pub fn parameter_pow_fields(params: Parameters) -> Result<Vec<(String, usize)>, Error> {
        let config = Self::checked_config(params)?;
        let mut fields = vec![
            ("starting_folding".into(), config.starting_folding_pow_bits),
            ("final_query".into(), config.final_pow_bits),
            ("final_folding".into(), config.final_folding_pow_bits),
        ];
        for (i, round) in config.round_parameters.iter().enumerate() {
            fields.push((format!("round_{i}_query"), round.pow_bits));
            fields.push((format!("round_{i}_folding"), round.folding_pow_bits));
        }
        Ok(fields)
    }
    pub fn new(params: Parameters) -> Result<Self, Error> {
        let config = Self::checked_config(params)?;
        let folding = FoldingFactor::Constant(5);
        #[cfg(feature = "research-test-hooks")]
        {
            let mut audit = PARAMETER_AUDIT.lock().expect("PCS parameter audit");
            if !audit.contains(&params) {
                audit.push(params);
            }
        }
        let fft_size = 1_usize
            .checked_shl(config.max_fft_size() as u32)
            .ok_or(Error::InvalidParameters)?;
        let permutation = Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(1));
        let mmcs = Mmcs::new(
            Hash::new(permutation.clone()),
            Compress::new(permutation.clone()),
            0,
        );
        let pcs = Pcs::new(config, Radix2DFTSmallBatch::new(fft_size), mmcs);
        let schedule: PointSchedule =
            std::iter::once(OpeningBatch::new(vec![0], Vec::new())).collect();
        let protocol = OpeningProtocol::new(vec![TableSpec::new(
            TableShape::new(params.num_variables, 1),
            schedule,
        )])
        .pad_to_min_num_variables(folding.at_round(0));
        Ok(Self {
            pool: None,
            pcs: Arc::new(pcs),
            permutation,
            protocol,
            params,
            binding: Vec::new(),
        })
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_required_pow_bits(&self) -> usize {
        self.pcs.config.max_pow_bits()
    }
    /// Bind every component transcript to an application-owned statement
    /// before any per-component challenge. The caller must authenticate and
    /// canonically encode the complete statement and all required roots.
    pub fn new_bound(params: Parameters, binding: Vec<u8>) -> Result<Self, Error> {
        if binding.is_empty() {
            return Err(Error::InvalidParameters);
        }
        let mut backend = Self::new(params)?;
        backend.binding = binding;
        Ok(backend)
    }
    /// Derive a table-shape-specific backend with identical security settings
    /// and application binding. This does not alter the PCS protocol.
    pub fn with_num_variables(&self, variables: usize) -> Result<Self, Error> {
        let mut params = self.params;
        params.num_variables = variables;
        let mut result = Self::new(params)?;
        result.binding = self.binding.clone();
        result.pool = self.pool.clone();
        Ok(result)
    }
    /// Set execution resources without changing any protocol parameter.
    pub fn set_execution_pool(&mut self, pool: ExecutionPool) {
        self.pool = Some(pool);
    }
    /// Share the configured pool with a separately constructed backend.
    pub fn inherit_execution_pool(&mut self, other: &Self) {
        self.pool = other.pool.clone();
    }
    /// Number of workers available to PCS internals.
    pub fn execution_threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(0, |pool| pool.current_num_threads())
    }
    /// Whether only the polynomial dimension differs between two backends.
    pub fn compatible_except_shape(&self, other: &Self) -> bool {
        self.params.version == other.params.version
            && self.params.security_bits == other.params.security_bits
            && self.params.pow_bits == other.params.pow_bits
            && self.binding == other.binding
    }
    /// Minimum supported WHIR polynomial dimension for the current backend.
    pub const fn minimum_num_variables() -> usize {
        5
    }
    /// Number of variables bound to the configured PCS table shape.
    pub fn num_variables(&self) -> usize {
        self.params.num_variables
    }
    pub fn context(&self) -> Context {
        let mut challenger = Challenger::new(self.permutation.clone());
        let mut domain = DomainSeparator::new(vec![]);
        self.pcs.add_domain_separator::<8>(&mut domain);
        domain.observe_domain_separator(&mut challenger);
        let mut context = Context {
            challenger,
            params: self.params,
            binding: self.binding.clone(),
            bound_commitments: Vec::new(),
            runtime: deferred::active_runtime(),
            pending: Vec::new(),
            next_opening: 0,
            fault: false,
        };
        if let Some(runtime) = &context.runtime {
            runtime.context_opened();
        }
        context.append(
            b"zkie-whir-backend-version",
            &self.params.version.to_le_bytes(),
        );
        if !self.binding.is_empty() {
            context.append(b"zkie-global-statement-v1", &self.binding);
        }
        if let Some(runtime) = context.runtime.clone() {
            match runtime.global_binding() {
                Ok(binding) if !binding.is_empty() => {
                    context.append(b"zkie-global-ready-manifest-v1", &binding)
                }
                Ok(_) => (),
                Err(_) => context.fault = true,
            }
        }
        context
    }
    fn check_context(&self, context: &Context) -> Result<(), Error> {
        if context.fault || context.params != self.params || context.binding != self.binding {
            Err(Error::ContextMismatch)
        } else {
            Ok(())
        }
    }
    /// Caller must bind the public statement and protocol metadata in the same
    /// context at the protocol-specified points, before sampling challenges.
    pub fn commit(
        &self,
        table: &[Scalar],
        context: &mut Context,
    ) -> Result<(Commitment, ProverData), Error> {
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::Commit);
        let _domain_metric = crate::metrics::DomainGuard::new(
            crate::metrics::DomainEvent::Commit,
            self.params.num_variables,
        );
        let pool = self.pool.as_ref().ok_or(Error::MissingExecutionResources)?;
        self.check_context(context)?;
        let len = 1_usize
            .checked_shl(self.params.num_variables as u32)
            .ok_or(Error::InvalidShape)?;
        if table.len() != len {
            return Err(Error::InvalidShape);
        }
        let witness = Layout::new_witness(
            vec![Table::new(RowMajorMatrix::new(table.to_vec(), len))],
            5,
        );
        context.append(b"zkie-whir-commitment-v1", b"");
        let (commitment, data) = pool.install(|| {
            <Pcs as MultilinearPcs<Ext, Challenger>>::commit(
                self.pcs.as_ref(),
                witness,
                &mut context.challenger,
            )
        });
        context
            .bound_commitments
            .push(Commitment(commitment.clone(), None));
        let root = Commitment(commitment.clone(), None);
        let data = ProverData {
            data: Arc::new(data),
            commitment,
            variables: self.params.num_variables,
            view: None,
            logical_source: None,
        };
        Ok((root, data))
    }
    /// Mirror the prover commit in the verifier-owned context before sampling.
    pub fn bind_commitment(
        &self,
        commitment: &Commitment,
        context: &mut Context,
    ) -> Result<(), Error> {
        self.check_context(context)?;
        // A parent transcript may bind a child-domain root. Dimension
        // compatibility is checked when that root is opened, not absorbed.
        if let Some(view) = &commitment.1 {
            if view.shapes.get(view.table).is_none() {
                return Err(Error::InvalidShape);
            }
            batch::variables(&view.shapes)?;
        }
        context.append(b"zkie-whir-commitment-v1", b"");
        if let Some(view) = &commitment.1 {
            context.append(
                b"stacked-view-v1",
                &bincode::serialize(view).map_err(|_| Error::InvalidShape)?,
            );
        }
        context.challenger.observe(commitment.0.clone());
        context.bound_commitments.push(commitment.clone());
        Ok(())
    }
    pub fn open(
        &self,
        data: ProverData,
        point: &[Scalar],
        context: &mut Context,
    ) -> Result<(Opening, Scalar), Error> {
        if context.runtime.is_some() {
            self.check_context(context)?;
            if data.variables != self.params.num_variables || point.len() != data.variables {
                return Err(Error::InvalidShape);
            }
            if !context.bound_commitments.contains(&data.commitment()) {
                return Err(Error::UnboundCommitment);
            }
            let value = deferred::evaluate(&data, point)?;
            let opening = Opening::pending();
            let origin = context.opening_origin();
            context.pending.push(deferred::Pending::Prover {
                backend: self.clone(),
                data,
                point: point.to_vec(),
                value,
                origin,
                opening: opening.clone(),
            });
            context.flush_openings("open-return");
            if context.fault {
                return Err(Error::OpeningRejected);
            }
            Ok((opening, value))
        } else {
            self.open_immediate(data, point, context)
        }
    }
    fn open_immediate(
        &self,
        data: ProverData,
        point: &[Scalar],
        context: &mut Context,
    ) -> Result<(Opening, Scalar), Error> {
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::Open);
        let _domain_metric = crate::metrics::DomainGuard::new(
            crate::metrics::DomainEvent::Open,
            self.params.num_variables,
        );
        self.check_context(context)?;
        if data.variables != self.params.num_variables {
            return Err(Error::InvalidShape);
        }
        if point.len() != self.params.num_variables {
            return Err(Error::InvalidShape);
        }
        if !context.bound_commitments.contains(&data.commitment()) {
            return Err(Error::UnboundCommitment);
        }
        let (physical, protocol) = self.view_protocol(&data.commitment())?;
        let point = Point::new(point.iter().rev().map(|&x| Ext::from(x)).collect());
        let proof = self
            .pool
            .as_ref()
            .ok_or(Error::MissingExecutionResources)?
            .install(|| {
                physical.pcs.open_at(
                    take_prover_data(data.data),
                    &protocol,
                    std::slice::from_ref(&point),
                    &mut context.challenger,
                )
            });
        let value: Scalar = proof.evals[0].current()[0]
            .as_base()
            .ok_or(Error::OpeningRejected)?;
        Ok((Opening::inline(proof), value))
    }
}

impl OpeningVerifier for Backend {
    type Commitment = Commitment;
    type Point = Vec<Scalar>;
    type Value = Scalar;
    type Opening = Opening;
    type Error = Error;
    type Context = Context;
    fn verify_opening(
        &self,
        commitment: &Commitment,
        point: &Vec<Scalar>,
        value: &Scalar,
        opening: &Opening,
        context: &mut Context,
    ) -> Result<(), Error> {
        if context.runtime.is_some() {
            self.check_context(context)?;
            if point.len() != self.params.num_variables {
                return Err(Error::InvalidShape);
            }
            if !context.bound_commitments.contains(commitment) {
                return Err(Error::UnboundCommitment);
            }
            let origin = context.opening_origin();
            context.pending.push(deferred::Pending::Verifier {
                backend: self.clone(),
                commitment: commitment.clone(),
                point: point.clone(),
                value: *value,
                origin,
                opening: opening.clone(),
            });
            context.flush_openings("verify-return");
            if context.fault {
                return Err(Error::OpeningRejected);
            }
            Ok(())
        } else {
            self.verify_immediate(commitment, point, value, opening, context)
        }
    }
}

impl crate::OpeningProver for Backend {
    type ProverData = ProverData;
    fn prove_opening(
        &self,
        data: ProverData,
        point: &Vec<Scalar>,
        context: &mut Context,
    ) -> Result<(Opening, Scalar), Error> {
        self.open(data, point, context)
    }
}

impl Backend {
    fn verify_immediate(
        &self,
        commitment: &Commitment,
        point: &Vec<Scalar>,
        value: &Scalar,
        opening: &Opening,
        context: &mut Context,
    ) -> Result<(), Error> {
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::VerifyOpen);
        let _domain_metric = crate::metrics::DomainGuard::new(
            crate::metrics::DomainEvent::VerifyOpen,
            self.params.num_variables,
        );
        self.check_context(context)?;
        if point.len() != self.params.num_variables {
            return Err(Error::InvalidShape);
        }
        if !context.bound_commitments.contains(commitment) {
            return Err(Error::UnboundCommitment);
        }
        let (physical, protocol) = self.view_protocol(commitment)?;
        let point = Point::new(point.iter().rev().map(|&x| Ext::from(x)).collect());
        let payload = opening.payload.lock().map_err(|_| Error::OpeningRejected)?;
        let raw = match payload.as_ref() {
            Some(deferred::Payload::Inline(raw)) => raw.as_ref(),
            _ => return Err(Error::OpeningRejected),
        };
        let evals = physical
            .pcs
            .verify_at(
                &commitment.0,
                raw,
                &protocol,
                std::slice::from_ref(&point),
                &mut context.challenger,
            )
            .map_err(|_| Error::OpeningRejected)?;
        let checked: Scalar = evals[0].current()[0]
            .as_base()
            .ok_or(Error::OpeningRejected)?;
        if checked != *value {
            return Err(Error::ValueMismatch);
        }
        Ok(())
    }
}

fn take_prover_data(data: Arc<RawData>) -> RawData {
    Arc::try_unwrap(data).unwrap_or_else(|shared| {
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::ProverDataClone);
        (*shared).clone()
    })
}
