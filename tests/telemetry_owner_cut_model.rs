//! Scripted single-owner model for the OPS-01/OPS-02 authoritative gauge cut
//! ([contract](../modules/recovery-telemetry/README.md)).
//!
//! The model exercises the capture, drain and exact-head validation protocol
//! from the owner-cut design: one registered source incarnation holding an
//! opaque issuance capability, one bounded ingress ring, one bounded collector
//! backlog, one outstanding cut attempt and one retained last-good gauge.
//! Drained records fold into a classified prefix as soon as they reconcile with
//! their own cumulative drop counter, so a collector that cannot obtain a valid
//! cut still holds a bounded amount of state. Tests script the owner boundary,
//! ring admission, validation and publication points with plain values. There
//! is no clock, thread, sleep, I/O, daflash import or production telemetry
//! path.
//!
//! Proof ceiling: this fixture proves only the listed deterministic
//! interleavings of one synthetic logical CPU-byte gauge. It does not prove
//! production atomicity, memory ordering, concurrency, lock freedom, I/O
//! isolation, performance, real-ledger accounting, or any scheduler, recovery
//! or Panel behavior. A separate source and concurrency review is required
//! before any real producer hook. The source capability is process-local to
//! this fixture and the counters use fixture widths.

mod model {
    use std::{
        collections::VecDeque,
        sync::atomic::{AtomicU64, Ordering},
    };

    /// Opaque issuance capability. The field is private to this module, so the
    /// harness cannot mint one and no accessor exposes it; every registration
    /// receives a fresh serial. The displayed `(engine, incarnation)` numbers
    /// are diagnostics, never authority: two registrations may show identical
    /// numbers and still differ here. Serials never wrap or repeat in this
    /// fixture process, including across independently created registries.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Authority(u64);

    impl PartialEq for Authority {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    impl Eq for Authority {}

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct SourceId {
        authority: Authority,
        engine: u32,
        incarnation: u32,
    }

    impl PartialEq for SourceId {
        /// Identity is the issued authority together with the displayed
        /// numbers. A registry never re-issues an authority, so equal displayed
        /// numbers alone never make two sources interchangeable.
        fn eq(&self, other: &Self) -> bool {
            self.authority == other.authority
                && self.engine == other.engine
                && self.incarnation == other.incarnation
        }
    }

    impl Eq for SourceId {}

    impl SourceId {
        pub(crate) fn engine(&self) -> u32 {
            self.engine
        }

        pub(crate) fn incarnation(&self) -> u32 {
            self.incarnation
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Lifecycle {
        Open,
        Closed,
        Retired,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Fence {
        source: SourceId,
        seq: u64,
        dropped: u64,
        lifecycle: Lifecycle,
    }

    impl Fence {
        pub(crate) fn source(&self) -> SourceId {
            self.source
        }

        pub(crate) fn seq(&self) -> u64 {
            self.seq
        }

        pub(crate) fn dropped(&self) -> u64 {
            self.dropped
        }

        pub(crate) fn lifecycle(&self) -> Lifecycle {
            self.lifecycle
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Record {
        source: SourceId,
        seq: u64,
        gauge: u64,
        dropped: u64,
    }

    impl Record {
        /// Harness-only constructor for a deliberately malformed or foreign
        /// record. Production records come only from a registered owner.
        pub(crate) fn scripted(source: SourceId, seq: u64, gauge: u64, dropped: u64) -> Self {
            Self { source, seq, gauge, dropped }
        }

        pub(crate) fn source(&self) -> SourceId {
            self.source
        }

        pub(crate) fn seq(&self) -> u64 {
            self.seq
        }

        pub(crate) fn gauge(&self) -> u64 {
            self.gauge
        }

        pub(crate) fn dropped(&self) -> u64 {
            self.dropped
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Cut {
        source: SourceId,
        seq: u64,
        dropped: u64,
        gauge: u64,
        sample_time: u64,
        lifecycle: Lifecycle,
    }

    impl Cut {
        pub(crate) fn source(&self) -> SourceId {
            self.source
        }

        pub(crate) fn seq(&self) -> u64 {
            self.seq
        }

        pub(crate) fn dropped(&self) -> u64 {
            self.dropped
        }

        pub(crate) fn gauge(&self) -> u64 {
            self.gauge
        }

        pub(crate) fn sample_time(&self) -> u64 {
            self.sample_time
        }

        pub(crate) fn lifecycle(&self) -> Lifecycle {
            self.lifecycle
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Config {
        pub(crate) limit: u64,
        pub(crate) ring_capacity: usize,
        /// Records the collector may hold without classifying them. It is
        /// independent of `ring_capacity`: a bounded producer ring does not
        /// bound collector retention.
        pub(crate) retained_capacity: usize,
        pub(crate) seq_ceiling: u64,
        pub(crate) drop_ceiling: u64,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Delta {
        Charge(u64),
        Refund(u64),
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Admission {
        TryRing,
        /// Scripted full-ring refusal. The model commits the mutation and
        /// finalizes it as a drop instead of admitting a record when the
        /// cumulative drop count can still be represented.
        Refuse,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Begin {
        NoOp,
        Denied,
        Opened,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Disposition {
        Accepted { seq: u64 },
        Dropped { seq: u64 },
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum OfferError {
        Closed,
        Retired,
        Busy,
        Underflow,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum CaptureError {
        Closed,
        Retired,
        ObservationInProgress,
        AlreadyOutstanding,
        NoRequest,
    }

    struct Observation {
        next_used: u64,
        admission: Admission,
    }

    pub(crate) struct Owner {
        source: SourceId,
        limit: u64,
        used: u64,
        seq: u64,
        dropped: u64,
        seq_ceiling: u64,
        drop_ceiling: u64,
        ring_capacity: usize,
        ring: VecDeque<Record>,
        lifecycle: Lifecycle,
        observation: Option<Observation>,
        outstanding: Option<u64>,
        sample_time: u64,
    }

    impl Owner {
        pub(crate) fn fence(&self) -> Fence {
            Fence {
                source: self.source,
                seq: self.seq,
                dropped: self.dropped,
                lifecycle: self.lifecycle,
            }
        }

        pub(crate) fn gauge(&self) -> u64 {
            self.used
        }

        pub(crate) fn busy(&self) -> bool {
            self.observation.is_some()
        }

        /// Opens one observation transaction for a real mutation. Zero deltas
        /// and denied charges return without opening a transaction or
        /// advancing the gauge. A refund larger than the gauge is an error,
        /// not a mutation.
        pub(crate) fn begin(
            &mut self,
            delta: Delta,
            admission: Admission,
        ) -> Result<Begin, OfferError> {
            match self.lifecycle {
                Lifecycle::Open => {}
                Lifecycle::Closed => return Err(OfferError::Closed),
                Lifecycle::Retired => return Err(OfferError::Retired),
            }
            if self.observation.is_some() {
                return Err(OfferError::Busy);
            }
            let next_used = match delta {
                Delta::Charge(0) | Delta::Refund(0) => return Ok(Begin::NoOp),
                Delta::Charge(amount) => match self.used.checked_add(amount) {
                    Some(next) if next <= self.limit => next,
                    _ => return Ok(Begin::Denied),
                },
                Delta::Refund(amount) => match self.used.checked_sub(amount) {
                    Some(next) => next,
                    None => return Err(OfferError::Underflow),
                },
            };
            if self.seq >= self.seq_ceiling {
                self.lifecycle = Lifecycle::Retired;
                return Err(OfferError::Retired);
            }
            self.observation = Some(Observation { next_used, admission });
            Ok(Begin::Opened)
        }

        /// Finalizes exactly one disposition. The new gauge, finalized head,
        /// cumulative drop count and sample time commit together. A drop that
        /// cannot be represented retires the source without advancing them.
        pub(crate) fn finalize(&mut self) -> Result<Disposition, OfferError> {
            match self.lifecycle {
                Lifecycle::Open => {}
                Lifecycle::Closed => return Err(OfferError::Closed),
                Lifecycle::Retired => return Err(OfferError::Retired),
            }
            let observation = match self.observation.take() {
                Some(observation) => observation,
                None => return Err(OfferError::Busy),
            };
            let will_drop = observation.admission == Admission::Refuse
                || self.ring.len() >= self.ring_capacity;
            if will_drop && self.dropped >= self.drop_ceiling {
                self.lifecycle = Lifecycle::Retired;
                return Err(OfferError::Retired);
            }
            let seq = self.seq + 1;
            if will_drop {
                self.dropped += 1;
            }
            self.seq = seq;
            self.used = observation.next_used;
            self.sample_time += 1;
            if will_drop {
                Ok(Disposition::Dropped { seq })
            } else {
                let record = Record {
                    source: self.source,
                    seq,
                    gauge: self.used,
                    dropped: self.dropped,
                };
                self.ring.push_back(record);
                Ok(Disposition::Accepted { seq })
            }
        }

        pub(crate) fn drain(&mut self) -> Vec<Record> {
            self.ring.drain(..).collect()
        }

        /// Consumes at most `max` records from the front of the ring. Records
        /// stay owned by the producer until a collector accepts them.
        pub(crate) fn drain_prefix(&mut self, max: usize) -> Vec<Record> {
            let take = max.min(self.ring.len());
            self.ring.drain(..take).collect()
        }

        /// Accepted records still owned by the producer ring.
        pub(crate) fn pending(&self) -> usize {
            self.ring.len()
        }

        pub(crate) fn close(&mut self) -> Result<(), OfferError> {
            match self.lifecycle {
                Lifecycle::Open => {}
                Lifecycle::Closed => return Err(OfferError::Closed),
                Lifecycle::Retired => return Err(OfferError::Retired),
            }
            if self.observation.is_some() {
                return Err(OfferError::Busy);
            }
            self.lifecycle = Lifecycle::Closed;
            self.outstanding = None;
            Ok(())
        }

        pub(crate) fn request_cut(&mut self, request: u64) -> Result<(), CaptureError> {
            match self.lifecycle {
                Lifecycle::Open => {}
                Lifecycle::Closed => return Err(CaptureError::Closed),
                Lifecycle::Retired => return Err(CaptureError::Retired),
            }
            if self.observation.is_some() {
                return Err(CaptureError::ObservationInProgress);
            }
            if self.outstanding.is_some() {
                return Err(CaptureError::AlreadyOutstanding);
            }
            self.outstanding = Some(request);
            Ok(())
        }

        pub(crate) fn reply_cut(&mut self, request: u64) -> Result<Cut, CaptureError> {
            // A terminal owner cancels pending requests. Report its lifecycle
            // so the collector can invalidate the current view on observation.
            match self.lifecycle {
                Lifecycle::Open => {}
                Lifecycle::Closed => {
                    self.outstanding = None;
                    return Err(CaptureError::Closed);
                }
                Lifecycle::Retired => {
                    self.outstanding = None;
                    return Err(CaptureError::Retired);
                }
            }
            if self.outstanding != Some(request) {
                return Err(CaptureError::NoRequest);
            }
            if self.observation.is_some() {
                return Err(CaptureError::ObservationInProgress);
            }
            self.outstanding = None;
            Ok(Cut {
                source: self.source,
                seq: self.seq,
                dropped: self.dropped,
                gauge: self.used,
                sample_time: self.sample_time,
                lifecycle: self.lifecycle,
            })
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Published {
        source: SourceId,
        seq: u64,
        dropped: u64,
        gauge: u64,
        sample_time: u64,
        validated_at: u64,
    }

    impl Published {
        pub(crate) fn source(&self) -> SourceId {
            self.source
        }

        pub(crate) fn seq(&self) -> u64 {
            self.seq
        }

        pub(crate) fn dropped(&self) -> u64 {
            self.dropped
        }

        pub(crate) fn gauge(&self) -> u64 {
            self.gauge
        }

        pub(crate) fn sample_time(&self) -> u64 {
            self.sample_time
        }

        pub(crate) fn validated_at(&self) -> u64 {
            self.validated_at
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum View {
        Unavailable,
        Observed(Published),
        Stale(Published),
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Validated {
        source: SourceId,
        seq: u64,
        dropped: u64,
        gauge: u64,
        sample_time: u64,
        validated_at: u64,
    }

    impl Validated {
        pub(crate) fn seq(&self) -> u64 {
            self.seq
        }

        pub(crate) fn dropped(&self) -> u64 {
            self.dropped
        }

        pub(crate) fn gauge(&self) -> u64 {
            self.gauge
        }

        pub(crate) fn sample_time(&self) -> u64 {
            self.sample_time
        }

        pub(crate) fn validated_at(&self) -> u64 {
            self.validated_at
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Reconciled {
        accepted: usize,
        missing: u64,
        gauge: u64,
    }

    impl Reconciled {
        pub(crate) fn accepted(&self) -> usize {
            self.accepted
        }

        pub(crate) fn missing(&self) -> u64 {
            self.missing
        }

        pub(crate) fn gauge(&self) -> u64 {
            self.gauge
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Reject {
        NoReply,
        WrongSource,
        LifecycleChanged,
        FenceChanged,
        StaleHead,
        LossRegression,
        InvalidGauge,
        Unreconciled,
        RecordOutOfRange,
        ObservationInProgress,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum RecordOutcome {
        Accepted,
        Duplicate,
        Stale,
        ForeignSource,
        OutOfOrder,
        /// The retained backlog is at its configured bound. The record is not
        /// stored and not discarded by the collector: a drain leaves it owned
        /// by the producer, so it is never relabelled as a producer drop.
        BacklogFull,
    }

    #[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
    pub(crate) struct DrainReport {
        pub(crate) accepted: usize,
        pub(crate) duplicate: usize,
        pub(crate) stale: usize,
        pub(crate) foreign_source: usize,
        pub(crate) out_of_order: usize,
        pub(crate) backlog_full: usize,
    }

    impl DrainReport {
        fn record(&mut self, outcome: RecordOutcome) {
            match outcome {
                RecordOutcome::Accepted => self.accepted += 1,
                RecordOutcome::Duplicate => self.duplicate += 1,
                RecordOutcome::Stale => self.stale += 1,
                RecordOutcome::ForeignSource => self.foreign_source += 1,
                RecordOutcome::OutOfOrder => self.out_of_order += 1,
                RecordOutcome::BacklogFull => self.backlog_full += 1,
            }
        }
    }

    /// The classified prefix: records drained from the producer ring and already
    /// reconciled against their own cumulative drop counter. It is the closed
    /// prefix the collector can prove without a cut. It never advances coverage
    /// by itself; a validated cut must match it exactly before coverage moves.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Classified {
        seq: u64,
        dropped: u64,
        accepted: u64,
        head_gauge: Option<u64>,
    }

    impl Classified {
        fn at(seq: u64, dropped: u64) -> Self {
            Self { seq, dropped, accepted: 0, head_gauge: None }
        }

        pub(crate) fn seq(&self) -> u64 {
            self.seq
        }

        pub(crate) fn dropped(&self) -> u64 {
            self.dropped
        }

        pub(crate) fn accepted(&self) -> u64 {
            self.accepted
        }

        pub(crate) fn head_gauge(&self) -> Option<u64> {
            self.head_gauge
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum CollectorError {
        AttemptInFlight,
        NoAttempt,
        WrongSource,
        OwnerBusy,
        OwnerClosed,
        OwnerRetired,
        NoRequest,
    }

    pub(crate) struct Collector {
        source: SourceId,
        limit: u64,
        retained_capacity: usize,
        coverage: u64,
        loss: u64,
        classified: Classified,
        retained: VecDeque<Record>,
        attempt: Option<u64>,
        reply: Option<Cut>,
        next_request: u64,
        view: View,
    }

    impl Collector {
        pub(crate) fn coverage(&self) -> u64 {
            self.coverage
        }

        pub(crate) fn loss(&self) -> u64 {
            self.loss
        }

        /// Records held without a classification yet. Bounded by
        /// `retained_capacity`, independently of the producer ring.
        pub(crate) fn retained(&self) -> usize {
            self.retained.len()
        }

        pub(crate) fn retained_capacity(&self) -> usize {
            self.retained_capacity
        }

        pub(crate) fn classified(&self) -> Classified {
            self.classified
        }

        pub(crate) fn view(&self) -> &View {
            &self.view
        }

        pub(crate) fn current(&self) -> Option<&Published> {
            match &self.view {
                View::Observed(published) => Some(published),
                _ => None,
            }
        }

        pub(crate) fn as_of(&self) -> Option<&Published> {
            match &self.view {
                View::Observed(published) | View::Stale(published) => Some(published),
                View::Unavailable => None,
            }
        }

        pub(crate) fn request(&mut self, owner: &mut Owner) -> Result<u64, CollectorError> {
            if self.attempt.is_some() || self.reply.is_some() {
                return Err(CollectorError::AttemptInFlight);
            }
            if owner.source != self.source {
                self.invalidate();
                return Err(CollectorError::WrongSource);
            }
            let request = self.next_request;
            match owner.request_cut(request) {
                Ok(()) => {
                    self.attempt = Some(request);
                    self.next_request = self.next_request.saturating_add(1);
                    Ok(request)
                }
                Err(CaptureError::Closed) => {
                    self.invalidate();
                    Err(CollectorError::OwnerClosed)
                }
                Err(CaptureError::Retired) => {
                    self.invalidate();
                    Err(CollectorError::OwnerRetired)
                }
                Err(CaptureError::ObservationInProgress) => Err(CollectorError::OwnerBusy),
                Err(CaptureError::AlreadyOutstanding) => Err(CollectorError::AttemptInFlight),
                Err(CaptureError::NoRequest) => Err(CollectorError::NoRequest),
            }
        }

        pub(crate) fn receive(&mut self, owner: &mut Owner) -> Result<Cut, CollectorError> {
            let request = match self.attempt {
                Some(request) => request,
                None => return Err(CollectorError::NoAttempt),
            };
            if owner.source != self.source {
                self.attempt = None;
                self.invalidate();
                return Err(CollectorError::WrongSource);
            }
            match owner.reply_cut(request) {
                Ok(cut) => {
                    self.attempt = None;
                    if cut.source != self.source {
                        self.invalidate();
                        return Err(CollectorError::WrongSource);
                    }
                    self.reply = Some(cut);
                    Ok(cut)
                }
                Err(CaptureError::ObservationInProgress) => Err(CollectorError::OwnerBusy),
                Err(CaptureError::Closed) => {
                    self.attempt = None;
                    self.invalidate();
                    Err(CollectorError::OwnerClosed)
                }
                Err(CaptureError::Retired) => {
                    self.attempt = None;
                    self.invalidate();
                    Err(CollectorError::OwnerRetired)
                }
                Err(CaptureError::NoRequest) => {
                    self.attempt = None;
                    Err(CollectorError::NoRequest)
                }
                Err(CaptureError::AlreadyOutstanding) => Err(CollectorError::AttemptInFlight),
            }
        }

        /// Harness-only injection of a reply from another incarnation.
        pub(crate) fn deliver_reply(&mut self, cut: Cut) -> Result<(), CollectorError> {
            if self.attempt.is_some() || self.reply.is_some() {
                return Err(CollectorError::AttemptInFlight);
            }
            self.reply = Some(cut);
            Ok(())
        }

        pub(crate) fn offer_record(&mut self, record: Record) -> RecordOutcome {
            if record.source != self.source {
                return RecordOutcome::ForeignSource;
            }
            if record.seq <= self.coverage {
                return RecordOutcome::Stale;
            }
            if record.seq <= self.classified.seq {
                return RecordOutcome::Duplicate;
            }
            if self.retained.iter().any(|held| held.seq == record.seq) {
                return RecordOutcome::Duplicate;
            }
            if self.retained.back().is_some_and(|last| record.seq <= last.seq) {
                return RecordOutcome::OutOfOrder;
            }
            if self.classifiable(&record) {
                self.classify(record);
                self.classify_retained_prefix();
                return RecordOutcome::Accepted;
            }
            if self.retained.len() < self.retained_capacity {
                self.retained.push_back(record);
                return RecordOutcome::Accepted;
            }
            RecordOutcome::BacklogFull
        }

        /// A record classifies only when it continues the prefix exactly: it is
        /// ahead of the prefix, fits the gauge ceiling, and its own cumulative
        /// drop counter equals the prefix's drops plus the gap before it.
        fn classifiable(&self, record: &Record) -> bool {
            if record.seq <= self.classified.seq {
                return false;
            }
            if record.gauge > self.limit {
                return false;
            }
            let gap = record.seq - self.classified.seq - 1;
            self.classified.dropped.checked_add(gap) == Some(record.dropped)
        }

        fn classify(&mut self, record: Record) {
            self.classified.seq = record.seq;
            self.classified.dropped = record.dropped;
            self.classified.accepted += 1;
            self.classified.head_gauge = Some(record.gauge);
        }

        fn classify_retained_prefix(&mut self) {
            while let Some(front) = self.retained.front().copied() {
                if !self.classifiable(&front) {
                    break;
                }
                let _ = self.retained.pop_front();
                self.classify(front);
            }
        }

        /// Consumes a bounded prefix of the producer ring. Records the
        /// collector cannot store stay owned by the producer, so nothing is
        /// discarded and the producer's drop counter is never charged for
        /// collector backpressure.
        pub(crate) fn drain(&mut self, owner: &mut Owner) -> DrainReport {
            let space = self.retained_capacity.saturating_sub(self.retained.len());
            let records = owner.drain_prefix(space);
            let mut report = DrainReport::default();
            for record in records {
                report.record(self.offer_record(record));
            }
            report
        }

        /// Arithmetic-only preview of a candidate. It is not validation and
        /// cannot publish or advance coverage.
        pub(crate) fn preview(&self, cut: &Cut) -> Result<Reconciled, Reject> {
            if cut.source != self.source {
                return Err(Reject::WrongSource);
            }
            reconcile(self.coverage, self.loss, &self.classified, cut, self.limit)
        }

        /// Validates a captured cut. `validated_at` is the validation boundary,
        /// carried explicitly and stored separately from the cut's sample time;
        /// neither validation nor delayed publication resets sample age. A
        /// failed validation keeps the classified prefix, so a later cut can
        /// still reconcile it instead of the collector stalling.
        pub(crate) fn validate(
            &mut self,
            owner: &Owner,
            validated_at: u64,
        ) -> Result<Validated, Reject> {
            let cut = match self.reply.take() {
                Some(cut) => cut,
                None => return Err(Reject::NoReply),
            };
            match self.check(owner, &cut, validated_at) {
                Ok(validated) => {
                    self.invalidate();
                    self.coverage = validated.seq;
                    self.loss = validated.dropped;
                    self.classified = Classified::at(self.coverage, self.loss);
                    Ok(validated)
                }
                Err(reject) => {
                    self.invalidate();
                    Err(reject)
                }
            }
        }

        fn check(&self, owner: &Owner, cut: &Cut, validated_at: u64) -> Result<Validated, Reject> {
            if cut.source != self.source {
                return Err(Reject::WrongSource);
            }
            if cut.lifecycle != Lifecycle::Open {
                return Err(Reject::LifecycleChanged);
            }
            if cut.seq < self.coverage {
                return Err(Reject::StaleHead);
            }
            if cut.dropped < self.loss {
                return Err(Reject::LossRegression);
            }
            if cut.gauge > self.limit {
                return Err(Reject::InvalidGauge);
            }
            if owner.busy() {
                return Err(Reject::ObservationInProgress);
            }
            let fence = owner.fence();
            if fence.source != cut.source {
                return Err(Reject::WrongSource);
            }
            if fence.lifecycle != cut.lifecycle {
                return Err(Reject::LifecycleChanged);
            }
            if fence.seq != cut.seq || fence.dropped != cut.dropped {
                return Err(Reject::FenceChanged);
            }
            if owner.gauge() != cut.gauge {
                return Err(Reject::InvalidGauge);
            }
            // A record still held inside the cut window cannot be proven by
            // this cut, so the candidate is refused rather than silently
            // treated as absent.
            if self.retained.front().is_some_and(|held| held.seq <= cut.seq) {
                return Err(Reject::RecordOutOfRange);
            }
            reconcile(self.coverage, self.loss, &self.classified, cut, self.limit)?;
            Ok(Validated {
                source: cut.source,
                seq: cut.seq,
                dropped: cut.dropped,
                gauge: cut.gauge,
                sample_time: cut.sample_time,
                validated_at,
            })
        }

        pub(crate) fn publish(&mut self, owner: &Owner, validated: Validated) {
            if validated.source != self.source || validated.seq < self.coverage {
                self.invalidate();
                return;
            }
            let published = Published {
                source: validated.source,
                seq: validated.seq,
                dropped: validated.dropped,
                gauge: validated.gauge,
                sample_time: validated.sample_time,
                validated_at: validated.validated_at,
            };
            let fence = owner.fence();
            let current = !owner.busy()
                && fence.source == validated.source
                && fence.seq == validated.seq
                && fence.dropped == validated.dropped
                && fence.lifecycle == Lifecycle::Open
                && owner.gauge() == validated.gauge;
            if current {
                self.view = View::Observed(published);
            } else {
                self.view = View::Stale(published);
            }
        }

        fn invalidate(&mut self) {
            if let View::Observed(published) = self.view {
                self.view = View::Stale(published);
            }
        }
    }

    /// Reconciles a classified prefix with one captured cut. For any advance
    /// `H0 -> H1`, `H1.head - H0.head = accepted_in_prefix + (H1.dropped -
    /// H0.dropped)`, and the missing sequences in `(H0.head, H1.head]` equal the
    /// drop delta, including any suffix. A still-owned accepted record is not a
    /// loss, and a cut recovers state, never missing events or their counters.
    fn reconcile(
        coverage: u64,
        loss: u64,
        classified: &Classified,
        cut: &Cut,
        limit: u64,
    ) -> Result<Reconciled, Reject> {
        if cut.seq < coverage {
            return Err(Reject::StaleHead);
        }
        if cut.dropped < loss {
            return Err(Reject::LossRegression);
        }
        if cut.gauge > limit {
            return Err(Reject::InvalidGauge);
        }
        if classified.seq < coverage || classified.dropped < loss {
            return Err(Reject::Unreconciled);
        }
        if cut.seq < classified.seq {
            return Err(Reject::StaleHead);
        }
        if cut.dropped < classified.dropped {
            return Err(Reject::LossRegression);
        }
        if cut.seq == classified.seq
            && classified.head_gauge.is_some_and(|gauge| gauge != cut.gauge)
        {
            return Err(Reject::InvalidGauge);
        }
        let missing_tail = cut.seq - classified.seq;
        let expected_dropped = match classified.dropped.checked_add(missing_tail) {
            Some(value) => value,
            None => return Err(Reject::Unreconciled),
        };
        if expected_dropped != cut.dropped {
            return Err(Reject::Unreconciled);
        }
        let span = cut.seq - coverage;
        let drop_delta = cut.dropped - loss;
        if classified.accepted.checked_add(drop_delta) != Some(span) {
            return Err(Reject::Unreconciled);
        }
        Ok(Reconciled {
            accepted: classified.accepted as usize,
            missing: drop_delta,
            gauge: cut.gauge,
        })
    }

    /// Issues source capabilities. Every registration receives a fresh opaque
    /// authority, so two sources that display the same engine and incarnation
    /// numbers are still distinct. This fixture does not persist identities.
    pub(crate) struct Registry;

    impl Registry {
        pub(crate) fn new() -> Self {
            Self
        }

        pub(crate) fn register(
            &mut self,
            engine: u32,
            incarnation: u32,
            config: Config,
        ) -> (Owner, Collector) {
            static NEXT_AUTHORITY: AtomicU64 = AtomicU64::new(1);
            let authority = Authority(
                NEXT_AUTHORITY
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| next.checked_add(1))
                    .expect("fixture source identities exhausted"),
            );
            let source = SourceId { authority, engine, incarnation };
            let owner = Owner {
                source,
                limit: config.limit,
                used: 0,
                seq: 0,
                dropped: 0,
                seq_ceiling: config.seq_ceiling,
                drop_ceiling: config.drop_ceiling,
                ring_capacity: config.ring_capacity,
                ring: VecDeque::new(),
                lifecycle: Lifecycle::Open,
                observation: None,
                outstanding: None,
                sample_time: 0,
            };
            let collector = Collector {
                source,
                limit: config.limit,
                retained_capacity: config.retained_capacity,
                coverage: 0,
                loss: 0,
                classified: Classified::at(0, 0),
                retained: VecDeque::new(),
                attempt: None,
                reply: None,
                next_request: 1,
                view: View::Unavailable,
            };
            (owner, collector)
        }
    }

    impl Default for Registry {
        fn default() -> Self {
            Self::new()
        }
    }
}

mod tests {
    use super::model::{
        Admission, Begin, CaptureError, Collector, CollectorError, Config, Delta, Disposition,
        Lifecycle, OfferError, Owner, Record, RecordOutcome, Registry, Reject, View,
    };

    fn config(retained_capacity: usize) -> Config {
        Config {
            limit: 128,
            ring_capacity: 2,
            retained_capacity,
            seq_ceiling: 64,
            drop_ceiling: 64,
        }
    }

    fn registry(incarnation: u32) -> (Owner, Collector) {
        Registry::new().register(1, incarnation, config(2))
    }

    fn registry_with(incarnation: u32, seq_ceiling: u64, drop_ceiling: u64) -> (Owner, Collector) {
        Registry::new().register(
            1,
            incarnation,
            Config {
                limit: 128,
                ring_capacity: 2,
                retained_capacity: 2,
                seq_ceiling,
                drop_ceiling,
            },
        )
    }

    fn accepted(owner: &mut Owner, delta: Delta) {
        assert_eq!(owner.begin(delta, Admission::TryRing), Ok(Begin::Opened));
        match owner.finalize() {
            Ok(Disposition::Accepted { .. }) => {}
            other => panic!("expected accepted disposition, got {other:?}"),
        }
    }

    fn dropped(owner: &mut Owner, delta: Delta) {
        assert_eq!(owner.begin(delta, Admission::TryRing), Ok(Begin::Opened));
        match owner.finalize() {
            Ok(Disposition::Dropped { .. }) => {}
            other => panic!("expected dropped disposition, got {other:?}"),
        }
    }

    fn refused(owner: &mut Owner, delta: Delta) {
        assert_eq!(owner.begin(delta, Admission::Refuse), Ok(Begin::Opened));
        match owner.finalize() {
            Ok(Disposition::Dropped { .. }) => {}
            other => panic!("expected refused ring disposition, got {other:?}"),
        }
    }

    #[test]
    fn baseline_capture_reconciles_tail_drop() {
        let (mut owner, mut collector) = registry(1);

        assert_eq!(owner.fence().seq(), 0);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.fence().lifecycle(), Lifecycle::Open);
        assert_eq!(owner.gauge(), 0);
        assert!(collector.current().is_none());
        assert!(matches!(collector.view(), View::Unavailable));

        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));

        assert_eq!(owner.begin(Delta::Charge(1000), Admission::TryRing), Ok(Begin::Denied));
        assert_eq!(owner.begin(Delta::Charge(0), Admission::TryRing), Ok(Begin::NoOp));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 48);

        // The ring holds sequences 1 and 2, so the refund finalizes as a
        // tail drop before any offer 4.
        dropped(&mut owner, Delta::Refund(48));
        assert_eq!(owner.fence().seq(), 3);
        assert_eq!(owner.fence().dropped(), 1);
        assert_eq!(owner.gauge(), 0);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 3);
        assert_eq!(cut.dropped(), 1);
        assert_eq!(cut.gauge(), 0);
        assert_eq!(cut.sample_time(), 3);
        assert_eq!(cut.lifecycle(), Lifecycle::Open);
        assert_eq!(cut.source().engine(), 1);
        assert_eq!(cut.source().incarnation(), 1);

        // Gauge zero is an observation only after the cut reconciles, never
        // an unavailable default.
        assert!(collector.current().is_none());
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);
        assert_eq!(report.duplicate, 0);
        assert_eq!(report.stale, 0);
        assert_eq!(report.foreign_source, 0);
        assert_eq!(report.out_of_order, 0);
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);

        let validated = collector.validate(&owner, 5).expect("validated cut");
        assert_eq!(validated.seq(), 3);
        assert_eq!(validated.dropped(), 1);
        assert_eq!(validated.gauge(), 0);
        assert_eq!(validated.sample_time(), 3);
        assert_eq!(validated.validated_at(), 5);
        // The validation boundary is a separate stamp from the sample time.
        assert_ne!(validated.sample_time(), validated.validated_at());
        assert_eq!(collector.coverage(), 3);
        assert_eq!(collector.loss(), 1);

        collector.publish(&owner, validated);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 3);
                assert_eq!(published.dropped(), 1);
                assert_eq!(published.gauge(), 0);
                assert_eq!(published.sample_time(), 3);
                assert_eq!(published.validated_at(), 5);
            }
            other => panic!("expected observed 0/128 gauge, got {other:?}"),
        }
    }

    #[test]
    fn pending_observation_blocks_capture_and_witness() {
        let (mut owner, mut collector) = registry(1);

        assert_eq!(owner.begin(Delta::Charge(32), Admission::TryRing), Ok(Begin::Opened));
        assert_eq!(owner.close(), Err(OfferError::Busy));
        assert_eq!(owner.request_cut(1), Err(CaptureError::ObservationInProgress));
        assert_eq!(collector.request(&mut owner), Err(CollectorError::OwnerBusy));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(collector.current().is_none());
        assert!(collector.as_of().is_none());

        assert_eq!(owner.finalize(), Ok(Disposition::Accepted { seq: 1 }));
        assert_eq!(owner.finalize(), Err(OfferError::Busy));
        assert_eq!(owner.fence().seq(), 1);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 32);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 1);
        assert_eq!(cut.gauge(), 32);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 1);
        let validated = collector.validate(&owner, 2).expect("validated cut");
        assert_eq!(validated.seq(), 1);
        assert_eq!(validated.gauge(), 32);
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 1);

        // A previously captured witness is not usable while a new offer is
        // open, even though the committed fence still matches it.
        assert_eq!(collector.request(&mut owner), Ok(2));
        let witness = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(witness.seq(), 1);
        assert_eq!(owner.begin(Delta::Charge(8), Admission::TryRing), Ok(Begin::Opened));
        assert_eq!(collector.validate(&owner, 4), Err(Reject::ObservationInProgress));
        assert_eq!(collector.coverage(), 1);
        assert_eq!(collector.loss(), 0);
        assert!(matches!(collector.view(), View::Stale(_)));

        assert_eq!(owner.finalize(), Ok(Disposition::Accepted { seq: 2 }));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.gauge(), 40);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 1);
        assert_eq!(collector.request(&mut owner), Ok(3));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 2);
        assert_eq!(cut.gauge(), 40);
        let validated = collector.validate(&owner, 6).expect("validated cut");
        assert_eq!(validated.seq(), 2);
        assert_eq!(validated.gauge(), 40);
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 2);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 2);
                assert_eq!(published.gauge(), 40);
            }
            other => panic!("expected observed 40/128 gauge, got {other:?}"),
        }
    }

    #[test]
    fn capture_reply_waits_for_finalization() {
        let (mut owner, _) = registry(2);
        assert_eq!(owner.request_cut(9), Ok(()));
        assert_eq!(owner.begin(Delta::Charge(8), Admission::TryRing), Ok(Begin::Opened));
        assert_eq!(owner.reply_cut(9), Err(CaptureError::ObservationInProgress));
        assert_eq!(owner.finalize(), Ok(Disposition::Accepted { seq: 1 }));
        let cut = owner.reply_cut(9).expect("cut reply");
        assert_eq!(cut.seq(), 1);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 8);
        assert_eq!(cut.lifecycle(), Lifecycle::Open);
    }

    #[test]
    fn inconsistent_record_head_pairing_is_rejected() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.gauge(), 48);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 2);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 48);

        // Discard the legitimate records and script a head record whose gauge
        // does not match the cut. The raw counts (two accepted, no drops)
        // still fit.
        let _ = owner.drain();
        let source = cut.source();
        assert_eq!(
            collector.offer_record(Record::scripted(source, 1, 32, 0)),
            RecordOutcome::Accepted
        );
        assert_eq!(
            collector.offer_record(Record::scripted(source, 2, 32, 0)),
            RecordOutcome::Accepted
        );

        assert_eq!(collector.validate(&owner, 3), Err(Reject::InvalidGauge));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(matches!(collector.view(), View::Unavailable));
    }

    #[test]
    fn intervening_advance_rejects_then_repair() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        dropped(&mut owner, Delta::Refund(48));
        assert_eq!(owner.fence().seq(), 3);
        assert_eq!(owner.fence().dropped(), 1);
        assert_eq!(owner.gauge(), 0);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let first = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(first.seq(), 3);
        assert_eq!(first.dropped(), 1);
        assert_eq!(first.gauge(), 0);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);
        let validated = collector.validate(&owner, 4).expect("validated cut");
        assert_eq!(validated.seq(), 3);
        assert_eq!(validated.gauge(), 0);
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 3);
        assert_eq!(collector.loss(), 1);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 3);
                assert_eq!(published.gauge(), 0);
            }
            other => panic!("expected observed 0/128 gauge, got {other:?}"),
        }

        // Capture at head 3, then advance with a forced ring refusal at 4
        // before validation.
        assert_eq!(collector.request(&mut owner), Ok(2));
        let stale = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(stale.seq(), 3);
        refused(&mut owner, Delta::Charge(8));
        assert_eq!(owner.fence().seq(), 4);
        assert_eq!(owner.fence().dropped(), 2);
        assert_eq!(owner.gauge(), 8);

        assert_eq!(collector.validate(&owner, 6), Err(Reject::FenceChanged));
        assert_eq!(collector.coverage(), 3);
        assert_eq!(collector.loss(), 1);
        assert!(collector.current().is_none());
        match collector.view() {
            View::Stale(published) => {
                assert_eq!(published.seq(), 3);
                assert_eq!(published.gauge(), 0);
                assert_eq!(published.sample_time(), 3);
            }
            other => panic!("expected stale last-good 0/128 gauge, got {other:?}"),
        }

        // A full cut restores 8/128 only after coverage reconciles through 4.
        assert_eq!(collector.request(&mut owner), Ok(3));
        let repair = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(repair.seq(), 4);
        assert_eq!(repair.dropped(), 2);
        assert_eq!(repair.gauge(), 8);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 0);
        let validated = collector.validate(&owner, 8).expect("validated cut");
        assert_eq!(validated.seq(), 4);
        assert_eq!(validated.dropped(), 2);
        assert_eq!(validated.gauge(), 8);
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 4);
        assert_eq!(collector.loss(), 2);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 4);
                assert_eq!(published.dropped(), 2);
                assert_eq!(published.gauge(), 8);
                assert_eq!(published.sample_time(), 4);
                assert_eq!(published.validated_at(), 8);
            }
            other => panic!("expected observed 8/128 gauge, got {other:?}"),
        }
    }

    #[test]
    fn tail_drop_after_validation_keeps_as_of_snapshot() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.gauge(), 48);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 2);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 48);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);

        let validated = collector.validate(&owner, 5).expect("validated cut");
        assert_eq!(validated.seq(), 2);
        assert_eq!(validated.gauge(), 48);
        assert_eq!(validated.sample_time(), 2);
        assert_eq!(validated.validated_at(), 5);
        // Validation is stamped at the validation boundary, not at the sample.
        assert_ne!(validated.sample_time(), validated.validated_at());

        // The same tail drop linearizes after validation and before
        // publication.
        refused(&mut owner, Delta::Refund(48));
        assert_eq!(owner.fence().seq(), 3);
        assert_eq!(owner.fence().dropped(), 1);
        assert_eq!(owner.gauge(), 0);

        collector.publish(&owner, validated);
        let snapshot = *collector.as_of().expect("as-of snapshot");
        assert_eq!(snapshot.seq(), 2);
        assert_eq!(snapshot.dropped(), 0);
        assert_eq!(snapshot.gauge(), 48);
        assert_eq!(snapshot.sample_time(), 2);
        assert_eq!(snapshot.validated_at(), 5);
        // Delayed publication keeps both stamps distinct and never resets
        // sample age: the sample is still 2, the validation boundary is 5.
        assert_ne!(snapshot.sample_time(), snapshot.validated_at());
        assert!(collector.current().is_none());
        match collector.view() {
            View::Stale(published) => {
                assert_eq!(published.seq(), 2);
                assert_eq!(published.sample_time(), 2);
            }
            other => panic!("expected stale as-of snapshot, got {other:?}"),
        }
        assert_eq!(collector.coverage(), 2);
        assert_eq!(collector.loss(), 0);

        // The old tuple is immutable after the newer head appears.
        assert_eq!(collector.as_of(), Some(&snapshot));

        // A new cut repairs currentness from coverage 2 through head 3.
        assert_eq!(collector.request(&mut owner), Ok(2));
        let repair = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(repair.seq(), 3);
        assert_eq!(repair.dropped(), 1);
        assert_eq!(repair.gauge(), 0);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 0);
        let validated = collector.validate(&owner, 9).expect("validated cut");
        assert_eq!(validated.seq(), 3);
        assert_eq!(validated.dropped(), 1);
        assert_eq!(validated.gauge(), 0);
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 3);
        assert_eq!(collector.loss(), 1);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 3);
                assert_eq!(published.gauge(), 0);
                assert_eq!(published.sample_time(), 3);
                assert_eq!(published.validated_at(), 9);
            }
            other => panic!("expected observed repaired gauge, got {other:?}"),
        }
    }

    #[test]
    fn close_before_validation_rejects_matching_numbers() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 2);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 48);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);

        assert_eq!(owner.close(), Ok(()));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.fence().lifecycle(), Lifecycle::Closed);
        assert_eq!(owner.gauge(), 48);

        // The numbers still match; only the lifecycle differs.
        assert_eq!(cut.seq(), owner.fence().seq());
        assert_eq!(cut.dropped(), owner.fence().dropped());
        assert_eq!(cut.gauge(), owner.gauge());
        assert_eq!(cut.lifecycle(), Lifecycle::Open);
        assert_eq!(owner.fence().lifecycle(), Lifecycle::Closed);

        assert_eq!(collector.validate(&owner, 3), Err(Reject::LifecycleChanged));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(collector.current().is_none());
        assert!(matches!(collector.view(), View::Unavailable));
    }

    #[test]
    fn close_after_validation_keeps_as_of_and_refuses_revival() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 2);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);
        let validated = collector.validate(&owner, 4).expect("validated cut");
        collector.publish(&owner, validated);
        let observed = *collector.current().expect("observed gauge");
        assert_eq!(observed.seq(), 2);
        assert_eq!(observed.dropped(), 0);
        assert_eq!(observed.gauge(), 48);
        assert_eq!(observed.sample_time(), 2);
        assert_eq!(observed.validated_at(), 4);

        assert_eq!(owner.close(), Ok(()));
        assert_eq!(owner.begin(Delta::Charge(8), Admission::TryRing), Err(OfferError::Closed));
        assert_eq!(owner.begin(Delta::Refund(8), Admission::TryRing), Err(OfferError::Closed));
        assert_eq!(owner.request_cut(2), Err(CaptureError::Closed));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 48);

        assert_eq!(collector.request(&mut owner), Err(CollectorError::OwnerClosed));
        assert!(collector.current().is_none());
        assert_eq!(collector.as_of(), Some(&observed));
        assert_eq!(collector.coverage(), 2);
        assert_eq!(collector.loss(), 0);

        // A closed source cannot revive or produce another observed cut.
        assert_eq!(collector.request(&mut owner), Err(CollectorError::OwnerClosed));
        assert!(matches!(collector.view(), View::Stale(_)));
        assert_eq!(collector.as_of(), Some(&observed));
    }

    #[test]
    fn close_during_outstanding_cut_invalidates_current_on_receive() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        assert_eq!(collector.request(&mut owner), Ok(1));
        collector.receive(&mut owner).expect("cut reply");
        assert_eq!(collector.drain(&mut owner).accepted, 1);
        let validated = collector.validate(&owner, 4).expect("validated cut");
        collector.publish(&owner, validated);
        let observed = *collector.current().expect("observed gauge");
        assert_eq!(observed.gauge(), 32);
        assert_eq!(observed.sample_time(), 1);
        assert_eq!(observed.validated_at(), 4);

        assert_eq!(collector.request(&mut owner), Ok(2));
        assert_eq!(owner.close(), Ok(()));
        assert_eq!(collector.receive(&mut owner), Err(CollectorError::OwnerClosed));
        assert!(collector.current().is_none());
        assert_eq!(collector.as_of(), Some(&observed));
        assert_eq!(collector.coverage(), 1);
        assert_eq!(collector.loss(), 0);
    }

    #[test]
    fn close_preserves_accepted_record_without_loss() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        assert_eq!(owner.fence().seq(), 1);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 32);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 1);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 32);

        // Close before the collector drains. The accepted record stays owned
        // and is not reclassified as a loss.
        assert_eq!(owner.close(), Ok(()));
        assert_eq!(owner.fence().seq(), 1);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.fence().lifecycle(), Lifecycle::Closed);

        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 1);
        assert_eq!(report.duplicate, 0);
        assert_eq!(report.stale, 0);
        assert_eq!(report.foreign_source, 0);
        assert_eq!(report.out_of_order, 0);

        // The drained record is a closed classified prefix: the collector can
        // prove the classification, yet it still cannot publish a closed
        // gauge. Classification and publishability are separate.
        let classified = collector.classified();
        assert_eq!(classified.seq(), 1);
        assert_eq!(classified.dropped(), 0);
        assert_eq!(classified.accepted(), 1);
        assert_eq!(classified.head_gauge(), Some(32));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.retained(), 0);

        let reconciled = collector.preview(&cut).expect("record reconciles");
        assert_eq!(reconciled.accepted(), 1);
        assert_eq!(reconciled.missing(), 0);
        assert_eq!(reconciled.gauge(), 32);

        // Arithmetic reconciles, but close before validation still rejects
        // the candidate.
        assert_eq!(collector.validate(&owner, 2), Err(Reject::LifecycleChanged));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(matches!(collector.view(), View::Unavailable));
    }

    #[test]
    fn reincarnation_rejects_prior_cut_and_record() {
        // Both incarnations are issued by one registry, so each holds a
        // distinct opaque authority even where numbers repeat.
        let mut issuer = Registry::new();
        let (mut first_owner, mut first_collector) = issuer.register(1, 1, config(2));
        accepted(&mut first_owner, Delta::Charge(32));
        let first_records = first_owner.drain();
        assert_eq!(first_records.len(), 1);
        assert_eq!(first_records[0].source().incarnation(), 1);
        assert_eq!(first_records[0].seq(), 1);
        assert_eq!(first_records[0].gauge(), 32);
        assert_eq!(first_records[0].dropped(), 0);
        assert_eq!(first_collector.offer_record(first_records[0]), RecordOutcome::Accepted);

        assert_eq!(first_collector.request(&mut first_owner), Ok(1));
        let first_cut = first_collector.receive(&mut first_owner).expect("cut reply");
        assert_eq!(first_cut.source().engine(), 1);
        assert_eq!(first_cut.source().incarnation(), 1);
        assert_eq!(first_cut.seq(), 1);
        let validated = first_collector.validate(&first_owner, 2).expect("validated cut");
        first_collector.publish(&first_owner, validated);
        let first_published = *first_collector.current().expect("observed gauge");
        assert_eq!(first_published.seq(), 1);
        assert_eq!(first_published.gauge(), 32);

        let (mut second_owner, mut second_collector) = issuer.register(1, 2, config(2));
        assert_eq!(second_owner.fence().source().engine(), 1);
        assert_eq!(second_owner.fence().source().incarnation(), 2);
        assert_eq!(second_owner.fence().seq(), 0);
        assert_eq!(second_owner.fence().dropped(), 0);
        assert_eq!(second_owner.gauge(), 0);
        assert!(second_collector.current().is_none());
        assert!(matches!(second_collector.view(), View::Unavailable));

        // Same displayed engine and numeric head, but a new incarnation.
        accepted(&mut second_owner, Delta::Charge(32));
        assert_eq!(second_owner.fence().seq(), 1);
        assert_eq!(second_owner.fence().dropped(), 0);
        assert_eq!(second_owner.gauge(), 32);

        assert_eq!(second_collector.deliver_reply(first_cut), Ok(()));
        assert_eq!(second_collector.validate(&second_owner, 3), Err(Reject::WrongSource));
        assert_eq!(second_collector.coverage(), 0);
        assert_eq!(second_collector.loss(), 0);
        assert!(second_collector.current().is_none());
        assert!(matches!(second_collector.view(), View::Unavailable));

        assert_eq!(second_collector.offer_record(first_records[0]), RecordOutcome::ForeignSource);
        assert_eq!(second_collector.coverage(), 0);
        assert_eq!(second_collector.loss(), 0);
        assert_eq!(second_owner.gauge(), 32);

        // The replacement remains unavailable until its own cut validates.
        assert_eq!(second_collector.request(&mut second_owner), Ok(1));
        let second_cut = second_collector.receive(&mut second_owner).expect("cut reply");
        assert_eq!(second_cut.source().incarnation(), 2);
        assert_eq!(second_cut.seq(), 1);
        assert!(second_collector.current().is_none());
        let report = second_collector.drain(&mut second_owner);
        assert_eq!(report.accepted, 1);
        let validated = second_collector.validate(&second_owner, 4).expect("validated cut");
        second_collector.publish(&second_owner, validated);
        match second_collector.view() {
            View::Observed(published) => {
                assert_eq!(published.source().incarnation(), 2);
                assert_eq!(published.seq(), 1);
                assert_eq!(published.gauge(), 32);
            }
            other => panic!("expected observed replacement gauge, got {other:?}"),
        }
    }

    #[test]
    fn duplicate_and_stale_records_do_not_relabel_outcomes() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        let records = owner.drain();
        assert_eq!(records.len(), 1);

        assert_eq!(collector.offer_record(records[0]), RecordOutcome::Accepted);
        assert_eq!(collector.offer_record(records[0]), RecordOutcome::Duplicate);
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 1);
        let validated = collector.validate(&owner, 2).expect("validated cut");
        collector.publish(&owner, validated);
        let observed = *collector.current().expect("observed gauge");
        assert_eq!(observed.seq(), 1);
        assert_eq!(observed.gauge(), 32);

        assert_eq!(collector.offer_record(records[0]), RecordOutcome::Stale);
        assert_eq!(collector.coverage(), 1);
        assert_eq!(collector.loss(), 0);
        assert_eq!(collector.current(), Some(&observed));

        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(collector.request(&mut owner), Ok(2));
        let stale_cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(stale_cut.seq(), 2);
        assert_eq!(stale_cut.gauge(), 48);

        accepted(&mut owner, Delta::Charge(8));
        assert_eq!(owner.fence().seq(), 3);
        assert_eq!(owner.gauge(), 56);
        assert_eq!(collector.validate(&owner, 4), Err(Reject::FenceChanged));
        assert_eq!(collector.coverage(), 1);
        assert_eq!(collector.loss(), 0);
        assert!(collector.current().is_none());
        match collector.view() {
            View::Stale(published) => {
                assert_eq!(published.seq(), 1);
                assert_eq!(published.gauge(), 32);
            }
            other => panic!("expected stale prior observation, got {other:?}"),
        }
        assert_eq!(collector.as_of(), Some(&observed));
        assert_eq!(collector.offer_record(records[0]), RecordOutcome::Stale);
    }

    #[test]
    fn middle_gap_matches_drop_delta() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        dropped(&mut owner, Delta::Refund(48));
        assert_eq!(owner.fence().seq(), 3);
        assert_eq!(owner.fence().dropped(), 1);
        assert_eq!(owner.gauge(), 0);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut3 = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut3.seq(), 3);
        assert_eq!(cut3.dropped(), 1);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);
        let validated = collector.validate(&owner, 2).expect("validated cut");
        assert_eq!(validated.seq(), 3);
        assert_eq!(validated.dropped(), 1);
        assert_eq!(validated.gauge(), 0);
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 3);
        assert_eq!(collector.loss(), 1);

        accepted(&mut owner, Delta::Charge(8));
        accepted(&mut owner, Delta::Charge(16));
        dropped(&mut owner, Delta::Refund(24));
        assert_eq!(owner.fence().seq(), 6);
        assert_eq!(owner.fence().dropped(), 2);
        assert_eq!(owner.gauge(), 0);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);

        accepted(&mut owner, Delta::Charge(8));
        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(owner.fence().seq(), 8);
        assert_eq!(owner.fence().dropped(), 2);
        assert_eq!(owner.gauge(), 24);

        assert_eq!(collector.request(&mut owner), Ok(2));
        let cut8 = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut8.seq(), 8);
        assert_eq!(cut8.dropped(), 2);
        assert_eq!(cut8.gauge(), 24);
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);
        let validated = collector.validate(&owner, 7).expect("validated cut");
        assert_eq!(validated.seq(), 8);
        assert_eq!(validated.dropped(), 2);
        assert_eq!(validated.gauge(), 24);
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 8);
        assert_eq!(collector.loss(), 2);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 8);
                assert_eq!(published.dropped(), 2);
                assert_eq!(published.gauge(), 24);
            }
            other => panic!("expected observed gauge after middle gap, got {other:?}"),
        }
    }

    #[test]
    fn missing_accepted_record_is_unreconciled() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 2);
        assert_eq!(cut.dropped(), 0);
        let records = owner.drain();
        assert_eq!(records.len(), 2);
        assert_eq!(collector.offer_record(records[0]), RecordOutcome::Accepted);

        // The second accepted record is withheld. A gap cannot be relabeled
        // as a drop, even though the raw head arithmetic is short by one.
        assert_eq!(collector.validate(&owner, 3), Err(Reject::Unreconciled));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(matches!(collector.view(), View::Unavailable));
    }

    #[test]
    fn sequence_ceiling_retires_without_wrap() {
        let (mut owner, mut collector) = registry_with(1, 2, 64);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 48);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 2);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 48);
        assert_eq!(cut.sample_time(), 2);

        assert_eq!(owner.begin(Delta::Charge(8), Admission::TryRing), Err(OfferError::Retired));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.fence().lifecycle(), Lifecycle::Retired);
        assert_eq!(owner.gauge(), 48);
        assert_eq!(owner.begin(Delta::Charge(0), Admission::TryRing), Err(OfferError::Retired));
        assert_eq!(owner.begin(Delta::Refund(8), Admission::TryRing), Err(OfferError::Retired));
        assert_eq!(owner.fence().seq(), 2);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.request_cut(2), Err(CaptureError::Retired));

        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);
        assert_eq!(collector.validate(&owner, 3), Err(Reject::LifecycleChanged));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(collector.current().is_none());
        assert!(matches!(collector.view(), View::Unavailable));
        assert_eq!(collector.request(&mut owner), Err(CollectorError::OwnerRetired));
    }

    #[test]
    fn drop_ceiling_retires_without_wrap() {
        let (mut owner, mut collector) = registry_with(1, 64, 1);
        accepted(&mut owner, Delta::Charge(32));
        accepted(&mut owner, Delta::Charge(16));
        dropped(&mut owner, Delta::Refund(48));
        assert_eq!(owner.fence().seq(), 3);
        assert_eq!(owner.fence().dropped(), 1);
        assert_eq!(owner.gauge(), 0);

        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 3);
        assert_eq!(cut.dropped(), 1);
        assert_eq!(cut.gauge(), 0);

        // The drop counter has reached its ceiling. The next distinct
        // transition cannot be represented, so finalization retires the
        // source without wrapping or committing the mutation.
        assert_eq!(owner.begin(Delta::Charge(8), Admission::Refuse), Ok(Begin::Opened));
        assert_eq!(owner.finalize(), Err(OfferError::Retired));
        assert_eq!(owner.fence().seq(), 3);
        assert_eq!(owner.fence().dropped(), 1);
        assert_eq!(owner.fence().lifecycle(), Lifecycle::Retired);
        assert_eq!(owner.gauge(), 0);
        assert_eq!(owner.finalize(), Err(OfferError::Retired));
        assert_eq!(owner.begin(Delta::Charge(0), Admission::TryRing), Err(OfferError::Retired));

        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 2);
        assert_eq!(collector.validate(&owner, 2), Err(Reject::LifecycleChanged));
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(collector.current().is_none());
        assert!(matches!(collector.view(), View::Unavailable));
        assert_eq!(collector.request(&mut owner), Err(CollectorError::OwnerRetired));
    }

    #[test]
    fn attempt_cap_and_empty_drain_do_not_advance() {
        let (mut owner, mut collector) = registry(1);
        assert_eq!(collector.request(&mut owner), Ok(1));
        assert_eq!(collector.request(&mut owner), Err(CollectorError::AttemptInFlight));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 0);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 0);
        assert_eq!(cut.sample_time(), 0);
        assert_eq!(cut.lifecycle(), Lifecycle::Open);

        assert_eq!(collector.request(&mut owner), Err(CollectorError::AttemptInFlight));
        let empty = collector.drain(&mut owner);
        assert_eq!(empty.accepted, 0);
        assert_eq!(empty.duplicate, 0);
        assert_eq!(empty.stale, 0);
        assert_eq!(empty.foreign_source, 0);
        assert_eq!(empty.out_of_order, 0);
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(collector.current().is_none());

        let validated = collector.validate(&owner, 7).expect("baseline cut");
        assert_eq!(validated.seq(), 0);
        assert_eq!(validated.dropped(), 0);
        assert_eq!(validated.gauge(), 0);
        assert_eq!(validated.sample_time(), 0);
        assert_eq!(validated.validated_at(), 7);
        collector.publish(&owner, validated);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 0);
                assert_eq!(published.dropped(), 0);
                assert_eq!(published.gauge(), 0);
                assert_eq!(published.sample_time(), 0);
                assert_eq!(published.validated_at(), 7);
            }
            other => panic!("expected observed baseline 0/128 gauge, got {other:?}"),
        }
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);

        // The owner also holds at most one outstanding cut request.
        let (mut second_owner, _) = registry(2);
        assert_eq!(second_owner.request_cut(1), Ok(()));
        assert_eq!(second_owner.request_cut(2), Err(CaptureError::AlreadyOutstanding));
        assert_eq!(second_owner.reply_cut(2), Err(CaptureError::NoRequest));
        let baseline = second_owner.reply_cut(1).expect("cut reply");
        assert_eq!(baseline.seq(), 0);

        assert_eq!(collector.request(&mut owner), Ok(2));
    }

    #[test]
    fn collector_backlog_is_bounded_and_conserves_accepted_records() {
        let (mut owner, mut collector) = registry(1);
        assert_eq!(collector.retained_capacity(), 2);
        assert_eq!(collector.retained(), 0);
        assert_eq!(owner.pending(), 0);

        // Three bounded batches of accepted records with no valid cut between
        // them. Classification keeps the collector backlog at zero, so a
        // bounded producer ring is not what bounds collector retention.
        for round in 1..=3u64 {
            accepted(&mut owner, Delta::Charge(8));
            accepted(&mut owner, Delta::Charge(8));
            let report = collector.drain(&mut owner);
            assert_eq!(report.accepted, 2);
            assert_eq!(report.duplicate, 0);
            assert_eq!(report.stale, 0);
            assert_eq!(report.foreign_source, 0);
            assert_eq!(report.out_of_order, 0);
            assert_eq!(report.backlog_full, 0);
            assert_eq!(collector.retained(), 0);
            assert!(collector.retained() <= collector.retained_capacity());
            assert_eq!(owner.pending(), 0);
            assert_eq!(collector.coverage(), 0);
            assert_eq!(collector.loss(), 0);
            assert!(collector.current().is_none());
            // Conservation inside the classified prefix: every sequence is
            // exactly one accepted record or one finalized drop.
            let classified = collector.classified();
            assert_eq!(classified.seq(), round * 2);
            assert_eq!(classified.accepted(), round * 2);
            assert_eq!(classified.dropped(), 0);
            assert_eq!(classified.seq() - classified.accepted(), classified.dropped());
        }

        // Repeated drains without a valid cut neither grow the backlog nor
        // advance coverage, and lose nothing.
        for _ in 0..3 {
            let report = collector.drain(&mut owner);
            assert_eq!(report.accepted, 0);
            assert_eq!(report.backlog_full, 0);
            assert_eq!(collector.retained(), 0);
            assert_eq!(collector.classified().seq(), 6);
            assert_eq!(collector.classified().accepted(), 6);
            assert_eq!(collector.classified().dropped(), 0);
            assert_eq!(collector.coverage(), 0);
            assert_eq!(collector.loss(), 0);
            assert_eq!(owner.pending(), 0);
            assert!(collector.current().is_none());
        }
        assert_eq!(owner.fence().seq(), 6);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 48);

        // The eventual valid cut reconciles the whole classified prefix and
        // recovers the gauge; nothing was charged to the producer.
        assert_eq!(collector.request(&mut owner), Ok(1));
        let cut = collector.receive(&mut owner).expect("cut reply");
        assert_eq!(cut.seq(), 6);
        assert_eq!(cut.dropped(), 0);
        assert_eq!(cut.gauge(), 48);
        assert_eq!(cut.sample_time(), 6);
        let validated = collector.validate(&owner, 9).expect("validated cut");
        assert_eq!(validated.seq(), 6);
        assert_eq!(validated.dropped(), 0);
        assert_eq!(validated.gauge(), 48);
        assert_eq!(validated.sample_time(), 6);
        assert_eq!(validated.validated_at(), 9);
        assert_ne!(validated.sample_time(), validated.validated_at());
        collector.publish(&owner, validated);
        assert_eq!(collector.coverage(), 6);
        assert_eq!(collector.loss(), 0);
        // The prefix restarts at the validated coverage.
        assert_eq!(collector.classified().seq(), 6);
        assert_eq!(collector.classified().accepted(), 0);
        assert_eq!(collector.classified().dropped(), 0);
        match collector.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 6);
                assert_eq!(published.dropped(), 0);
                assert_eq!(published.gauge(), 48);
                assert_eq!(published.sample_time(), 6);
                assert_eq!(published.validated_at(), 9);
            }
            other => panic!("expected observed 48/128 gauge, got {other:?}"),
        }
    }

    #[test]
    fn retained_backlog_refuses_overflow_without_discard() {
        let (mut owner, mut collector) = registry(1);
        accepted(&mut owner, Delta::Charge(32));
        assert_eq!(owner.fence().seq(), 1);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 32);
        assert_eq!(owner.pending(), 1);
        let source = owner.fence().source();

        // A record ahead of the classified prefix cannot be proved yet. It is
        // retained, never folded on trust, discarded, or charged to the
        // producer as a drop.
        assert_eq!(
            collector.offer_record(Record::scripted(source, 3, 16, 1)),
            RecordOutcome::Accepted
        );
        assert_eq!(collector.retained(), 1);
        assert_eq!(collector.classified().seq(), 0);
        assert_eq!(collector.classified().accepted(), 0);
        assert_eq!(
            collector.offer_record(Record::scripted(source, 4, 24, 1)),
            RecordOutcome::Accepted
        );
        assert_eq!(collector.retained(), 2);
        assert_eq!(collector.retained(), collector.retained_capacity());

        // The bound is literal and independent of the producer ring: the next
        // unclassifiable record is refused rather than stored or dropped.
        assert_eq!(
            collector.offer_record(Record::scripted(source, 5, 32, 1)),
            RecordOutcome::BacklogFull
        );
        assert_eq!(collector.retained(), 2);
        assert_eq!(collector.classified().seq(), 0);
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
        assert!(collector.current().is_none());
        assert!(matches!(collector.view(), View::Unavailable));

        // A full backlog stops the drain at its bound. The accepted record
        // stays owned by the producer, so head and dropped are unchanged.
        let report = collector.drain(&mut owner);
        assert_eq!(report.accepted, 0);
        assert_eq!(report.duplicate, 0);
        assert_eq!(report.stale, 0);
        assert_eq!(report.foreign_source, 0);
        assert_eq!(report.out_of_order, 0);
        assert_eq!(report.backlog_full, 0);
        assert_eq!(owner.pending(), 1);
        assert_eq!(owner.fence().seq(), 1);
        assert_eq!(owner.fence().dropped(), 0);
        assert_eq!(owner.gauge(), 32);
        assert_eq!(collector.retained(), 2);
        assert_eq!(collector.coverage(), 0);
        assert_eq!(collector.loss(), 0);
    }

    #[test]
    fn identical_displayed_identity_is_not_authority() {
        let (mut owner_a, mut collector_a) = Registry::new().register(1, 1, config(2));
        let (mut owner_b, mut collector_b) = Registry::new().register(1, 1, config(2));

        // Both sources display the same engine and incarnation numbers.
        assert_eq!(owner_a.fence().source().engine(), 1);
        assert_eq!(owner_a.fence().source().incarnation(), 1);
        assert_eq!(owner_b.fence().source().engine(), 1);
        assert_eq!(owner_b.fence().source().incarnation(), 1);
        // The issued authority is opaque and distinct, so the sources differ.
        assert_ne!(owner_a.fence().source(), owner_b.fence().source());

        accepted(&mut owner_a, Delta::Charge(32));
        accepted(&mut owner_b, Delta::Charge(32));
        assert_eq!(owner_a.fence().seq(), 1);
        assert_eq!(owner_b.fence().seq(), 1);
        assert_eq!(owner_a.gauge(), 32);
        assert_eq!(owner_b.gauge(), 32);

        // The rightful issuance captures, validates and publishes its cut.
        assert_eq!(collector_a.request(&mut owner_a), Ok(1));
        let cut_a = collector_a.receive(&mut owner_a).expect("cut reply");
        assert_eq!(cut_a.source().engine(), 1);
        assert_eq!(cut_a.source().incarnation(), 1);
        assert_eq!(cut_a.seq(), 1);
        assert_eq!(cut_a.dropped(), 0);
        assert_eq!(cut_a.gauge(), 32);
        let records_a = owner_a.drain();
        assert_eq!(records_a.len(), 1);
        assert_eq!(records_a[0].seq(), 1);
        assert_eq!(collector_a.offer_record(records_a[0]), RecordOutcome::Accepted);
        let validated_a = collector_a.validate(&owner_a, 3).expect("rightful cut validates");
        collector_a.publish(&owner_a, validated_a);
        assert_eq!(collector_a.coverage(), 1);
        match collector_a.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 1);
                assert_eq!(published.dropped(), 0);
                assert_eq!(published.gauge(), 32);
            }
            other => panic!("expected observed 32/128 gauge, got {other:?}"),
        }

        // B denies A's cut although every displayed number matches.
        assert_eq!(collector_b.deliver_reply(cut_a), Ok(()));
        assert_eq!(collector_b.validate(&owner_b, 4), Err(Reject::WrongSource));
        assert_eq!(collector_b.coverage(), 0);
        assert_eq!(collector_b.loss(), 0);
        assert!(collector_b.current().is_none());
        assert!(matches!(collector_b.view(), View::Unavailable));

        // A's accepted record is foreign to B, never stale or duplicate.
        assert_eq!(collector_b.offer_record(records_a[0]), RecordOutcome::ForeignSource);
        assert_eq!(collector_b.coverage(), 0);
        assert_eq!(collector_b.loss(), 0);
        assert_eq!(collector_b.retained(), 0);

        // A's live owner is refused as B's cut source too.
        assert_eq!(collector_b.request(&mut owner_a), Err(CollectorError::WrongSource));
        assert_eq!(collector_b.coverage(), 0);
        assert!(collector_b.current().is_none());

        // B's own issuance succeeds on identical displayed numbers.
        assert_eq!(collector_b.request(&mut owner_b), Ok(1));
        let cut_b = collector_b.receive(&mut owner_b).expect("cut reply");
        assert_eq!(cut_b.source().engine(), 1);
        assert_eq!(cut_b.source().incarnation(), 1);
        assert_ne!(cut_b.source(), cut_a.source());
        assert_eq!(cut_b.seq(), 1);
        assert_eq!(cut_b.dropped(), 0);
        assert_eq!(cut_b.gauge(), 32);
        let report = collector_b.drain(&mut owner_b);
        assert_eq!(report.accepted, 1);
        let validated_b = collector_b.validate(&owner_b, 6).expect("own cut validates");
        collector_b.publish(&owner_b, validated_b);
        assert_eq!(collector_b.coverage(), 1);
        match collector_b.view() {
            View::Observed(published) => {
                assert_eq!(published.seq(), 1);
                assert_eq!(published.dropped(), 0);
                assert_eq!(published.gauge(), 32);
                assert_eq!(published.sample_time(), 1);
                assert_eq!(published.validated_at(), 6);
            }
            other => panic!("expected observed 32/128 gauge, got {other:?}"),
        }
    }
}
