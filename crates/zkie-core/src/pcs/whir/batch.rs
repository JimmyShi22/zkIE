//! Checked adapter to the existing WHIR prescribed-point stacking API.
//! Logical identities and request scheduling are owned by the caller.
use super::layout::SharedLayout;
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Shape {
    pub variables: usize,
    pub columns: usize,
}
impl Shape {
    pub fn elements(&self) -> Result<usize, Error> {
        if self.columns == 0 || self.variables < Backend::minimum_num_variables() {
            return Err(Error::InvalidShape);
        }
        1usize
            .checked_shl(u32::try_from(self.variables).map_err(|_| Error::InvalidShape)?)
            .and_then(|n| n.checked_mul(self.columns))
            .ok_or(Error::InvalidShape)
    }
}

/// One table/local point; column and value order are verifier-owned.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Request {
    pub table: usize,
    pub columns: Vec<usize>,
    pub point: Vec<Scalar>,
    pub values: Vec<Scalar>,
}
#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Root {
    commitment: Commitment,
    shapes: SharedLayout,
}
#[derive(Clone)]
pub struct Data {
    data: Arc<RawData>,
    root: Root,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof(RawProof);

/// Parameter validation uses the actual stacked domain, not the largest table.
pub fn variables(shapes: &[Shape]) -> Result<usize, Error> {
    if shapes.is_empty() {
        return Err(Error::InvalidShape);
    }
    let total = shapes.iter().try_fold(0usize, |n, s| {
        n.checked_add(s.elements()?).ok_or(Error::InvalidShape)
    })?;
    let padded = total
        .checked_next_power_of_two()
        .ok_or(Error::InvalidShape)?;
    Ok(padded.trailing_zeros() as usize)
}

pub struct BatchBackend {
    backend: Backend,
    shapes: SharedLayout,
}
impl BatchBackend {
    pub fn new(base: &Backend, shapes: Vec<Shape>) -> Result<Self, Error> {
        let backend = base.with_num_variables(variables(&shapes)?)?;
        Ok(Self {
            backend,
            shapes: shapes.into(),
        })
    }
    pub fn shapes(&self) -> &[Shape] {
        &self.shapes
    }
    pub fn num_variables(&self) -> usize {
        self.backend.num_variables()
    }
    pub fn context(&self, binding: &[u8]) -> Result<Context, Error> {
        if binding.is_empty() {
            return Err(Error::InvalidParameters);
        }
        let mut ctx = self.backend.context();
        ctx.append(b"zkie-whir-stacked-prescribed-v1", binding);
        let layout = bincode::serialize(&self.shapes).map_err(|_| Error::InvalidShape)?;
        ctx.append(b"table-layout", &layout);
        Ok(ctx)
    }
    pub fn commit(
        &self,
        columns: Vec<Vec<Scalar>>,
        ctx: &mut Context,
    ) -> Result<(Root, Data), Error> {
        self.backend.check_context(ctx)?;
        if columns.len() != self.shapes.len() {
            return Err(Error::InvalidShape);
        }
        let tables = columns
            .into_iter()
            .zip(&self.shapes)
            .map(|(data, shape)| {
                if data.len() != shape.elements()? {
                    return Err(Error::InvalidShape);
                }
                Ok(Table::new(RowMajorMatrix::new(
                    data,
                    1usize << shape.variables,
                )))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let witness = Layout::new_witness(tables, Backend::minimum_num_variables());
        let pool = self
            .backend
            .pool
            .as_ref()
            .ok_or(Error::MissingExecutionResources)?;
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::Commit);
        let _domain = crate::metrics::DomainGuard::new(
            crate::metrics::DomainEvent::Commit,
            self.num_variables(),
        );
        ctx.append(b"zkie-whir-stacked-root-v1", b"");
        let (raw, data) = pool.install(|| {
            <Pcs as MultilinearPcs<Ext, Challenger>>::commit(
                self.backend.pcs.as_ref(),
                witness,
                &mut ctx.challenger,
            )
        });
        ctx.bound_commitments.push(Commitment(raw.clone(), None));
        let root = Root {
            commitment: Commitment(raw, None),
            shapes: self.shapes.clone(),
        };
        Ok((
            root.clone(),
            Data {
                data: Arc::new(data),
                root,
            },
        ))
    }
    pub fn bind(&self, root: &Root, ctx: &mut Context) -> Result<(), Error> {
        self.backend.check_context(ctx)?;
        if root.shapes != self.shapes {
            return Err(Error::InvalidShape);
        }
        ctx.append(b"zkie-whir-stacked-root-v1", b"");
        ctx.challenger.observe(root.commitment.0.clone());
        ctx.bound_commitments.push(root.commitment.clone());
        Ok(())
    }
    fn plan(&self, requests: &[Request]) -> Result<(OpeningProtocol, Vec<Point<Ext>>), Error> {
        if requests.is_empty() {
            return Err(Error::InvalidShape);
        }
        let mut schedules: Vec<PointSchedule> = self
            .shapes
            .iter()
            .map(|_| PointSchedule::default())
            .collect();
        let mut points = Vec::with_capacity(requests.len());
        let mut previous = 0;
        for (ordinal, r) in requests.iter().enumerate() {
            let shape = self.shapes.get(r.table).ok_or(Error::InvalidShape)?;
            if (ordinal > 0 && r.table < previous)
                || r.point.len() != shape.variables
                || r.columns.is_empty()
                || r.columns.len() != r.values.len()
                || r.columns.iter().any(|&c| c >= shape.columns)
                || r.columns.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(Error::InvalidShape);
            }
            previous = r.table;
            schedules[r.table].push(OpeningBatch::new(r.columns.clone(), Vec::new()));
            points.push(Point::new(
                r.point.iter().rev().map(|&v| Ext::from(v)).collect(),
            ));
        }
        let protocol = OpeningProtocol::new(
            self.shapes
                .iter()
                .zip(schedules)
                .map(|(s, schedule)| {
                    TableSpec::new(TableShape::new(s.variables, s.columns), schedule)
                })
                .collect(),
        );
        Ok((protocol, points))
    }
    fn prepare(
        &self,
        root: &Root,
        requests: &[Request],
        ctx: &mut Context,
    ) -> Result<(OpeningProtocol, Vec<Point<Ext>>), Error> {
        self.backend.check_context(ctx)?;
        if root.shapes != self.shapes || !ctx.bound_commitments.contains(&root.commitment) {
            return Err(Error::UnboundCommitment);
        }
        let plan = self.plan(requests)?;
        // The complete verifier-owned manifest is bound before backend aggregation.
        ctx.append(
            b"zkie-whir-stacked-requests-v1",
            &bincode::serialize(requests).map_err(|_| Error::InvalidShape)?,
        );
        Ok(plan)
    }
    pub fn open(
        &self,
        data: Data,
        requests: &[Request],
        ctx: &mut Context,
    ) -> Result<Proof, Error> {
        let (protocol, points) = self.prepare(&data.root, requests, ctx)?;
        let pool = self
            .backend
            .pool
            .as_ref()
            .ok_or(Error::MissingExecutionResources)?;
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::Open);
        let _domain = crate::metrics::DomainGuard::new(
            crate::metrics::DomainEvent::Open,
            self.num_variables(),
        );
        let proof = pool.install(|| {
            self.backend.pcs.open_at(
                take_prover_data(data.data),
                &protocol,
                &points,
                &mut ctx.challenger,
            )
        });
        if proof.evals.len() != requests.len() {
            return Err(Error::OpeningRejected);
        }
        for (evals, r) in proof.evals.iter().zip(requests) {
            if evals.current().len() != r.values.len()
                || evals
                    .current()
                    .iter()
                    .zip(&r.values)
                    .any(|(v, expected)| v.as_base() != Some(*expected))
            {
                return Err(Error::ValueMismatch);
            }
        }
        Ok(Proof(proof))
    }
    pub fn verify(
        &self,
        root: &Root,
        requests: &[Request],
        proof: &Proof,
        ctx: &mut Context,
    ) -> Result<(), Error> {
        let (protocol, points) = self.prepare(root, requests, ctx)?;
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::VerifyOpen);
        let _domain = crate::metrics::DomainGuard::new(
            crate::metrics::DomainEvent::VerifyOpen,
            self.num_variables(),
        );
        let checked = self
            .backend
            .pcs
            .verify_at(
                &root.commitment.0,
                &proof.0,
                &protocol,
                &points,
                &mut ctx.challenger,
            )
            .map_err(|_| Error::OpeningRejected)?;
        if checked.len() != requests.len() {
            return Err(Error::OpeningRejected);
        }
        for (evals, r) in checked.iter().zip(requests) {
            if evals.current().len() != r.values.len()
                || evals
                    .current()
                    .iter()
                    .zip(&r.values)
                    .any(|(v, expected)| v.as_base() != Some(*expected))
            {
                return Err(Error::ValueMismatch);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct View {
    pub shapes: SharedLayout,
    pub table: usize,
}
impl Commitment {
    pub fn table_index(&self) -> usize {
        self.1.as_ref().map_or(0, |v| v.table)
    }
}
impl BatchBackend {
    /// Adopt a published root and its native layout, without recommitment.
    pub fn existing(base: &Backend, root: &Commitment) -> Result<(Self, Root), Error> {
        base.validate_view(root)?;
        let shapes = root
            .1
            .as_ref()
            .map(|v| v.shapes.clone())
            .unwrap_or_else(|| {
                vec![Shape {
                    variables: base.num_variables(),
                    columns: 1,
                }]
                .into()
            });
        let backend = Self::new(base, shapes.to_vec())?;
        Ok((
            backend,
            Root {
                commitment: Commitment(root.0.clone(), None),
                shapes,
            },
        ))
    }
    pub fn existing_data(&self, data: ProverData) -> Result<Data, Error> {
        let shapes = data
            .view
            .as_ref()
            .map(|v| v.shapes.clone())
            .unwrap_or_else(|| {
                vec![Shape {
                    variables: data.variables,
                    columns: 1,
                }]
                .into()
            });
        if self.shapes != shapes {
            return Err(Error::InvalidShape);
        }
        Ok(Data {
            data: data.data,
            root: Root {
                commitment: Commitment(data.commitment, None),
                shapes: self.shapes.clone(),
            },
        })
    }
}
impl Backend {
    pub fn configuration_key(&self) -> Result<Vec<u8>, Error> {
        bincode::serialize(&(self.params, &self.binding)).map_err(|_| Error::InvalidParameters)
    }

    pub fn physical_key(&self, root: &Commitment) -> Result<Vec<u8>, Error> {
        self.validate_view(root)?;
        let shapes = root
            .1
            .as_ref()
            .map(|v| v.shapes.clone())
            .unwrap_or_else(|| {
                vec![Shape {
                    variables: self.num_variables(),
                    columns: 1,
                }]
                .into()
            });
        let mut params = self.params;
        params.num_variables = variables(&shapes)?;
        Backend::parameter_capacity(params)?;
        let canonical = Root {
            commitment: Commitment(root.0.clone(), None),
            shapes,
        };
        // Exactly the existing key encoding; no FFT tables are needed to name a root.
        bincode::serialize(&(params, &self.binding, &canonical))
            .map_err(|_| Error::InvalidParameters)
    }
    pub(super) fn validate_view(&self, root: &Commitment) -> Result<(), Error> {
        if let Some(v) = &root.1 {
            let shape = v.shapes.get(v.table).ok_or(Error::InvalidShape)?;
            if shape.variables != self.num_variables() || shape.columns != 1 {
                return Err(Error::InvalidShape);
            }
            variables(&v.shapes)?;
        }
        Ok(())
    }
    pub(super) fn view_protocol(
        &self,
        root: &Commitment,
    ) -> Result<(Backend, OpeningProtocol), Error> {
        self.validate_view(root)?;
        if let Some(view) = &root.1 {
            let backend = self.with_num_variables(variables(&view.shapes)?)?;
            let specs = view
                .shapes
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let mut schedule = PointSchedule::default();
                    if i == view.table {
                        schedule.push(OpeningBatch::new(vec![0], Vec::new()));
                    }
                    TableSpec::new(TableShape::new(s.variables, s.columns), schedule)
                })
                .collect();
            Ok((backend, OpeningProtocol::new(specs)))
        } else {
            Ok((self.clone(), self.protocol.clone()))
        }
    }
    /// Reconstruct the ready-set layout from verifier-owned native dimensions.
    pub fn validate_ready(&self, roots: &[Commitment], variables: &[usize]) -> Result<(), Error> {
        if roots.len() != variables.len() {
            return Err(Error::InvalidShape);
        }
        let shapes: Vec<_> = variables
            .iter()
            .map(|&variables| Shape {
                variables,
                columns: 1,
            })
            .collect();
        let Some(runtime) = deferred::active_runtime() else {
            if roots.iter().any(|r| r.1.is_some()) {
                return Err(Error::InvalidShape);
            }
            return Ok(());
        };
        if runtime.global_ready(self, roots, variables)? {
            return Ok(());
        }
        let mut cursor = 0;
        for count in runtime.group_ready(&shapes)? {
            if count == 0 || cursor + count > roots.len() {
                return Err(Error::InvalidShape);
            }
            let expected = shapes[cursor..cursor + count].to_vec();
            for i in 0..count {
                if roots[cursor + i].1
                    != Some(View {
                        shapes: expected.clone().into(),
                        table: i,
                    })
                    || roots[cursor + i].0 != roots[cursor].0
                {
                    return Err(Error::InvalidShape);
                }
            }
            cursor += count;
        }
        if cursor != roots.len() {
            return Err(Error::InvalidShape);
        }
        Ok(())
    }
    /// Forward witness preparation: no commitment or Fiat-Shamir sampling.
    pub fn identity_for_source(&self, source: &[u8]) -> Result<Vec<u8>, Error> {
        deferred::active_runtime()
            .ok_or(Error::InvalidParameters)?
            .identity_for_source(source)
    }
    pub fn register_ready(&self, source: &[u8], tables: &[Vec<Scalar>]) -> Result<(), Error> {
        deferred::active_runtime()
            .ok_or(Error::InvalidParameters)?
            .register_ready(self, source, tables)
    }
    pub fn commit_ready_named(
        &self,
        source: &[u8],
        tables: &[Vec<Scalar>],
    ) -> Result<Vec<(Commitment, ProverData)>, Error> {
        if source.is_empty() {
            return Err(Error::InvalidParameters);
        }
        if let Some(runtime) = deferred::active_runtime() {
            return runtime.named_ready(self, source, tables);
        }
        self.commit_ready(tables)
    }
    /// Caller declares a set already ready before its next challenge. The
    /// execution runtime chooses a bounded grouping; no future witnesses wait.
    pub fn commit_ready(
        &self,
        tables: &[Vec<Scalar>],
    ) -> Result<Vec<(Commitment, ProverData)>, Error> {
        let Some(runtime) = deferred::active_runtime() else {
            return tables
                .iter()
                .map(|table| {
                    if !table.len().is_power_of_two() {
                        return Err(Error::InvalidShape);
                    }
                    let b = self.with_num_variables(table.len().trailing_zeros() as usize)?;
                    b.commit(table, &mut b.context())
                })
                .collect();
        };
        let shapes = tables
            .iter()
            .map(|t| {
                if !t.len().is_power_of_two() {
                    return Err(Error::InvalidShape);
                }
                let s = Shape {
                    variables: t.len().trailing_zeros() as usize,
                    columns: 1,
                };
                s.elements()?;
                Ok(s)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let groups = runtime.group_ready(&shapes)?;
        let mut cursor = 0;
        let mut result = Vec::new();
        for count in groups {
            if count == 0 || cursor + count > tables.len() {
                return Err(Error::InvalidShape);
            }
            let subset = shapes[cursor..cursor + count].to_vec();
            let batch = BatchBackend::new(self, subset.clone())?;
            let mut ctx = batch.context(b"ready-polynomial-set-v1")?;
            let (root, data) = batch.commit(tables[cursor..cursor + count].to_vec(), &mut ctx)?;
            for (i, shape) in subset.iter().enumerate() {
                let view = View {
                    shapes: subset.clone().into(),
                    table: i,
                };
                result.push((
                    Commitment(root.commitment.0.clone(), Some(view.clone())),
                    ProverData {
                        data: data.data.clone(),
                        commitment: root.commitment.0.clone(),
                        variables: shape.variables,
                        view: Some(view),
                        logical_source: None,
                    },
                ));
            }
            runtime.stacked(&subset);
            cursor += count;
        }
        if cursor != tables.len() {
            return Err(Error::InvalidShape);
        }
        Ok(result)
    }
}
impl ProverData {
    /// Prover-side catalogue metadata; authenticated roots and range relations
    /// still bind the values. Never infer a logical owner from equal root bytes.
    pub fn with_source_identity(mut self, owner: Vec<u8>, part: u32) -> Self {
        self.logical_source = Some((owner, part));
        self
    }
    pub fn source_identity(&self) -> Option<(Vec<u8>, u32)> {
        self.logical_source.clone()
    }
    pub fn commitment(&self) -> Commitment {
        Commitment(self.commitment.clone(), self.view.clone())
    }
}

impl Data {
    /// Resolve one logical polynomial without cloning every sibling view.
    pub fn view(&self, index: usize) -> Result<(Commitment, ProverData), Error> {
        let shape = self.root.shapes.get(index).ok_or(Error::InvalidShape)?;
        if shape.columns != 1 {
            return Err(Error::InvalidShape);
        }
        let view = View {
            shapes: self.root.shapes.clone(),
            table: index,
        };
        Ok((
            Commitment(self.root.commitment.0.clone(), Some(view.clone())),
            ProverData {
                data: self.data.clone(),
                commitment: self.root.commitment.0.clone(),
                variables: shape.variables,
                view: Some(view),
                logical_source: None,
            },
        ))
    }
    pub fn views(&self) -> Result<Vec<(Commitment, ProverData)>, Error> {
        (0..self.root.shapes.len()).map(|i| self.view(i)).collect()
    }
}

impl Root {
    pub fn shapes(&self) -> &[Shape] {
        &self.shapes
    }
    pub fn view(&self, index: usize) -> Result<Commitment, Error> {
        let shape = self.shapes.get(index).ok_or(Error::InvalidShape)?;
        if shape.columns != 1 {
            return Err(Error::InvalidShape);
        }
        variables(&self.shapes)?;
        Ok(Commitment(
            self.commitment.0.clone(),
            Some(View {
                shapes: self.shapes.clone(),
                table: index,
            }),
        ))
    }
}
