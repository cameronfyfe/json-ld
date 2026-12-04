//! Memoization of the context processing algorithm.
use std::{
	collections::VecDeque,
	sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use rdf_syntax::{Iri, IriBuf};

use super::JsonLdContextProcessingOptions;
use crate::{
	JsonLdBacktraceBuf, JsonLdBacktraceBuilder, JsonLdDocumentForm, JsonLdLocatedError,
	JsonLdWarning,
	algorithms::{AsyncJsonLdEnvironment, JsonLdEnvironment},
	context::RawJsonLdProcessedContext,
	syntax::JsonLdContext,
};

/// Cache of processed contexts.
///
/// Processing a context that references remote contexts is expensive, and the
/// same contexts are usually processed over and over: every expansion of a
/// document starting with `"@context": "https://www.w3.org/ns/credentials/v2"`
/// processes that context again. Attaching a cache to an environment with
/// [`JsonLdCachedEnvironment`] lets the context processing algorithm reuse
/// earlier results instead.
///
/// A result is reused when the local context, the active context (including its
/// term definitions), the base URL, the processing options and the source
/// location are all equal to those it was computed from. Warnings emitted while
/// computing it are replayed on every reuse. Failures are never cached.
///
/// # Loaders
///
/// The cache does not know which loader produced a result. It assumes that
/// every environment it is used with resolves each IRI to the same document
/// for as long as the cache is in use. Do not share a cache between loaders
/// that disagree on the content of a document, and call [`Self::clear`] when
/// the documents a loader returns change.
///
/// # Capacity
///
/// The cache holds at most [`Self::capacity`] results. When it is full, storing
/// a new result evicts the oldest one.
///
/// # Example
///
/// ```
/// use json_ld::{
///     JsonLdDocument, JsonLdProcessor,
///     algorithms::{JsonLdCachedEnvironment, JsonLdContextCache},
///     json_syntax::{JsonParse, JsonValue},
/// };
/// use rdf_syntax::{IriBuf, iri};
/// use std::collections::HashMap;
///
/// let context_iri = iri!("https://example.com/context.jsonld");
/// let (context, _) = JsonValue::parse_str(
///     r#"{ "@context": { "name": "http://xmlns.com/foaf/0.1/name" } }"#,
/// )
/// .unwrap();
///
/// let mut loader = HashMap::<IriBuf, JsonLdDocument>::new();
/// loader.insert(
///     context_iri.to_owned(),
///     JsonLdDocument::new(Some(context_iri.to_owned()), None, context),
/// );
///
/// let cache = JsonLdContextCache::new();
/// for name in ["Alice", "Bob"] {
///     let (value, _) = JsonValue::parse_str(&format!(
///         r#"{{ "@context": "{context_iri}", "name": "{name}" }}"#
///     ))
///     .unwrap();
///
///     let document = JsonLdDocument::new(None, None, value);
///     let expanded = document
///         .expand(JsonLdCachedEnvironment::new(&loader, &cache))
///         .unwrap();
///     assert!(!expanded.is_empty());
/// }
///
/// // The context was processed once, then reused for the second document.
/// assert_eq!(cache.len(), 1);
/// ```
pub struct JsonLdContextCache {
	capacity: usize,
	entries: Mutex<VecDeque<Arc<Entry>>>,
}

impl JsonLdContextCache {
	/// Default capacity of a cache created with [`Self::new`].
	pub const DEFAULT_CAPACITY: usize = 256;

	/// Creates an empty cache holding at most [`Self::DEFAULT_CAPACITY`]
	/// results.
	pub fn new() -> Self {
		Self::with_capacity(Self::DEFAULT_CAPACITY)
	}

	/// Creates an empty cache holding at most `capacity` results.
	///
	/// A cache with a capacity of `0` never stores anything.
	pub fn with_capacity(capacity: usize) -> Self {
		Self {
			capacity,
			entries: Mutex::new(VecDeque::new()),
		}
	}

	/// Returns the maximum number of results this cache holds.
	pub fn capacity(&self) -> usize {
		self.capacity
	}

	/// Returns the number of results currently stored.
	pub fn len(&self) -> usize {
		self.entries().len()
	}

	/// Checks if no result is currently stored.
	pub fn is_empty(&self) -> bool {
		self.entries().is_empty()
	}

	/// Removes every stored result.
	pub fn clear(&self) {
		self.entries().clear()
	}

	/// Locks the entries.
	///
	/// The entries are never left in an inconsistent state, so a poisoned
	/// lock is recovered instead of propagating the panic.
	fn entries(&self) -> MutexGuard<'_, VecDeque<Arc<Entry>>> {
		self.entries.lock().unwrap_or_else(PoisonError::into_inner)
	}

	/// Processes `local_context`, reusing an earlier result if possible.
	pub(super) async fn process(
		&self,
		env: &impl AsyncJsonLdEnvironment,
		local_context: &JsonLdContext,
		base_url: Option<&Iri>,
		active_context: &RawJsonLdProcessedContext,
		options: JsonLdContextProcessingOptions,
		location: JsonLdBacktraceBuilder<'_>,
	) -> Result<RawJsonLdProcessedContext, JsonLdLocatedError> {
		let Some(key) = Key::new(local_context, base_url, active_context, options, location) else {
			return local_context
				.process_uncached(env, base_url, active_context, options, location)
				.await;
		};

		if let Some(entry) = self.get(&key) {
			for warning in &entry.warnings {
				env.warn(warning.clone())
			}

			return Ok(entry.result.clone());
		}

		let recorder = WarningRecorder::new(env);
		let result = local_context
			.process_uncached(&recorder, base_url, active_context, options, location)
			.await?;

		self.insert(Entry {
			key: key.into_owned(),
			result: result.clone(),
			warnings: recorder.into_warnings(),
		});

		Ok(result)
	}

	fn get(&self, key: &Key<'_>) -> Option<Arc<Entry>> {
		self.entries()
			.iter()
			.find(|entry| entry.key.matches(key))
			.cloned()
	}

	fn insert(&self, entry: Entry) {
		let mut entries = self.entries();
		entries.push_back(Arc::new(entry));
		while entries.len() > self.capacity {
			entries.pop_front();
		}
	}
}

impl Default for JsonLdContextCache {
	fn default() -> Self {
		Self::new()
	}
}

/// Everything the result of processing a context depends on, besides the
/// loaded documents.
struct Key<'a> {
	local_context: &'a JsonLdContext,
	base_url: Option<&'a Iri>,
	active_context: &'a RawJsonLdProcessedContext,
	options: JsonLdContextProcessingOptions,
	location: JsonLdBacktraceBuf,
}

impl<'a> Key<'a> {
	/// Creates a key, or returns `None` if the result must not be cached.
	///
	/// Processed term definitions record the location they were defined at.
	/// Locations inside intermediate documents (e.g. the expanded document,
	/// during compaction) hold a reference to the whole document, which the
	/// cache would keep alive, so those results are not cached.
	fn new(
		local_context: &'a JsonLdContext,
		base_url: Option<&'a Iri>,
		active_context: &'a RawJsonLdProcessedContext,
		options: JsonLdContextProcessingOptions,
		location: JsonLdBacktraceBuilder<'_>,
	) -> Option<Self> {
		let location = location.build();
		location
			.iter()
			.all(|frame| frame.file.form == JsonLdDocumentForm::Original)
			.then_some(Self {
				local_context,
				base_url,
				active_context,
				options,
				location,
			})
	}

	fn into_owned(self) -> OwnedKey {
		OwnedKey {
			local_context: self.local_context.clone(),
			base_url: self.base_url.map(ToOwned::to_owned),
			active_context: self.active_context.clone(),
			options: self.options,
			location: self.location,
		}
	}
}

/// Owned counterpart of [`Key`], stored in the cache.
struct OwnedKey {
	local_context: JsonLdContext,
	base_url: Option<IriBuf>,
	active_context: RawJsonLdProcessedContext,
	options: JsonLdContextProcessingOptions,
	location: JsonLdBacktraceBuf,
}

impl OwnedKey {
	/// Checks if this key is equal to `key`, comparing the cheapest fields
	/// first.
	fn matches(&self, key: &Key<'_>) -> bool {
		self.options == key.options
			&& self.base_url.as_deref() == key.base_url
			&& self.location == key.location
			&& self.local_context == *key.local_context
			&& same_context(&self.active_context, key.active_context)
	}
}

/// Checks that two processed contexts are equal, including their term
/// definitions and those of their previous contexts.
///
/// [`RawJsonLdProcessedContext`]'s `PartialEq` implementation ignores term
/// definitions.
fn same_context(a: &RawJsonLdProcessedContext, b: &RawJsonLdProcessedContext) -> bool {
	a == b
		&& a.definitions() == b.definitions()
		&& match (a.previous_context(), b.previous_context()) {
			(Some(a), Some(b)) => same_context(a, b),
			(None, None) => true,
			_ => false,
		}
}

struct Entry {
	key: OwnedKey,
	result: RawJsonLdProcessedContext,
	warnings: Vec<JsonLdWarning>,
}

/// Environment forwarding to `E`, recording the warnings emitted.
struct WarningRecorder<'a, E: ?Sized> {
	env: &'a E,
	warnings: Mutex<Vec<JsonLdWarning>>,
}

impl<'a, E: ?Sized> WarningRecorder<'a, E> {
	fn new(env: &'a E) -> Self {
		Self {
			env,
			warnings: Mutex::default(),
		}
	}

	fn into_warnings(self) -> Vec<JsonLdWarning> {
		self.warnings
			.into_inner()
			.unwrap_or_else(PoisonError::into_inner)
	}
}

impl<E: ?Sized + AsyncJsonLdEnvironment> AsyncJsonLdEnvironment for WarningRecorder<'_, E> {
	type Loader = E::Loader;

	fn loader(&self) -> &Self::Loader {
		self.env.loader()
	}

	fn warn(&self, w: JsonLdWarning) {
		self.warnings
			.lock()
			.unwrap_or_else(PoisonError::into_inner)
			.push(w.clone());
		self.env.warn(w)
	}
}

/// Environment `E` using a [`JsonLdContextCache`].
///
/// See [`JsonLdContextCache`] for an example.
pub struct JsonLdCachedEnvironment<'a, E> {
	env: E,
	cache: &'a JsonLdContextCache,
}

impl<'a, E> JsonLdCachedEnvironment<'a, E> {
	/// Uses `cache` to process contexts in `env`.
	pub fn new(env: E, cache: &'a JsonLdContextCache) -> Self {
		Self { env, cache }
	}

	/// Returns the inner environment.
	pub fn into_inner(self) -> E {
		self.env
	}
}

impl<E: AsyncJsonLdEnvironment> AsyncJsonLdEnvironment for JsonLdCachedEnvironment<'_, E> {
	type Loader = E::Loader;

	fn loader(&self) -> &Self::Loader {
		self.env.loader()
	}

	fn warn(&self, w: JsonLdWarning) {
		self.env.warn(w)
	}

	fn context_cache(&self) -> Option<&JsonLdContextCache> {
		Some(self.cache)
	}
}

impl<E: JsonLdEnvironment> JsonLdEnvironment for JsonLdCachedEnvironment<'_, E> {
	type Loader = E::Loader;

	fn loader(&self) -> &Self::Loader {
		self.env.loader()
	}

	fn warn(&self, w: JsonLdWarning) {
		self.env.warn(w)
	}

	fn context_cache(&self) -> Option<&JsonLdContextCache> {
		Some(self.cache)
	}
}

#[cfg(test)]
mod tests {
	use std::sync::{
		Arc, Mutex,
		atomic::{AtomicUsize, Ordering},
	};

	use futures::executor::block_on;
	use json_syntax::{JsonParse, JsonValue};
	use rdf_syntax::{Iri, iri};

	use super::{JsonLdCachedEnvironment, JsonLdContextCache, same_context};
	use crate::{
		JsonLdBacktraceBuilder, JsonLdDocument, JsonLdExpandedDocument, JsonLdLoadError,
		JsonLdLoader, JsonLdSourceFileRef, JsonLdWarning,
		algorithms::{JsonLdContextProcessingOptions, JsonLdEnvironment},
		context::RawJsonLdProcessedContext,
		syntax::JsonLdContext,
	};

	const REMOTE: &Iri = iri!("https://example.com/context.jsonld");

	const REMOTE_CONTEXT: &str = r#"{
		"@context": {
			"name": "http://xmlns.com/foaf/0.1/name",
			"knownBy": { "@reverse": "@knows" }
		}
	}"#;

	fn json(s: &str) -> JsonValue {
		JsonValue::parse_str(s).unwrap().0
	}

	fn context(s: &str) -> JsonLdContext {
		json_syntax::from_value(json(s)).unwrap()
	}

	/// Serves [`REMOTE_CONTEXT`] at [`REMOTE`], counting loads.
	#[derive(Default)]
	struct TestLoader(AtomicUsize);

	impl JsonLdLoader for TestLoader {
		fn load(&self, url: &Iri) -> Result<JsonLdDocument, JsonLdLoadError> {
			self.0.fetch_add(1, Ordering::SeqCst);
			if url == REMOTE {
				Ok(JsonLdDocument::new(
					Some(url.to_owned()),
					None,
					json(REMOTE_CONTEXT),
				))
			} else {
				Err(JsonLdLoadError::new(
					url.to_owned(),
					anyhow::anyhow!("not found"),
				))
			}
		}
	}

	/// Environment using [`TestLoader`] and recording warnings.
	#[derive(Default)]
	struct TestEnvironment {
		loader: TestLoader,
		warnings: Mutex<Vec<String>>,
	}

	impl TestEnvironment {
		fn loads(&self) -> usize {
			self.loader.0.load(Ordering::SeqCst)
		}

		fn warnings(&self) -> usize {
			self.warnings.lock().unwrap().len()
		}
	}

	impl JsonLdEnvironment for &TestEnvironment {
		type Loader = TestLoader;

		fn loader(&self) -> &Self::Loader {
			&self.loader
		}

		fn warn(&self, w: JsonLdWarning) {
			self.warnings.lock().unwrap().push(w.to_string())
		}
	}

	/// Inputs of [`process`], defaulting to processing `[REMOTE]` against the
	/// initial context.
	struct Input {
		local: JsonLdContext,
		active: RawJsonLdProcessedContext,
		base_url: Option<&'static Iri>,
		options: JsonLdContextProcessingOptions,
		document: Option<&'static Iri>,
	}

	impl Default for Input {
		fn default() -> Self {
			Self {
				local: context(&format!(r#"["{REMOTE}"]"#)),
				active: RawJsonLdProcessedContext::new(None),
				base_url: None,
				options: JsonLdContextProcessingOptions::default(),
				document: None,
			}
		}
	}

	fn process(
		env: &TestEnvironment,
		cache: Option<&JsonLdContextCache>,
		input: &Input,
	) -> Result<RawJsonLdProcessedContext, crate::JsonLdLocatedError> {
		let location =
			JsonLdBacktraceBuilder::new().file(JsonLdSourceFileRef::original(input.document));
		let env = env.into_async_environment();
		let result = match cache {
			Some(cache) => block_on(input.local.process_with(
				JsonLdCachedEnvironment::new(env, cache),
				input.base_url,
				&input.active,
				input.options,
				location,
			)),
			None => block_on(input.local.process_with(
				env,
				input.base_url,
				&input.active,
				input.options,
				location,
			)),
		};
		result.map(|processed| processed.into_raw())
	}

	/// Processes `input` without a cache, then twice with `cache`, checking
	/// that the results agree, and returns the number of loads made with the
	/// cache.
	fn check(cache: &JsonLdContextCache, input: &Input) -> usize {
		let expected = process(&TestEnvironment::default(), None, input).unwrap();
		let env = TestEnvironment::default();
		for _ in 0..2 {
			let result = process(&env, Some(cache), input).unwrap();
			assert!(same_context(&result, &expected));
		}
		env.loads()
	}

	#[test]
	fn reuses_results() {
		let cache = JsonLdContextCache::new();
		assert_eq!(check(&cache, &Input::default()), 1);
		assert_eq!(cache.len(), 1);
	}

	/// Processes `local` against the initial context, without a cache.
	fn active_context(local: &str) -> RawJsonLdProcessedContext {
		let env = TestEnvironment::default();
		block_on(context(local).process((&env).into_async_environment(), None))
			.unwrap()
			.into_raw()
	}

	#[test]
	fn distinguishes_inputs() {
		let cache = JsonLdContextCache::new();
		check(&cache, &Input::default());

		let inputs = [
			Input {
				local: context(&format!(
					r#"["{REMOTE}", {{ "@vocab": "http://example.com/" }}]"#
				)),
				..Input::default()
			},
			Input {
				active: active_context(r#"{ "title": "http://example.com/a" }"#),
				..Input::default()
			},
			// Only differs from the previous active context by a term
			// definition.
			Input {
				active: active_context(r#"{ "title": "http://example.com/b" }"#),
				..Input::default()
			},
			Input {
				base_url: Some(iri!("https://example.com/base")),
				..Input::default()
			},
			Input {
				options: JsonLdContextProcessingOptions::default().with_override(),
				..Input::default()
			},
			Input {
				document: Some(iri!("https://example.com/document.jsonld")),
				..Input::default()
			},
		];

		for (i, input) in inputs.iter().enumerate() {
			assert_eq!(check(&cache, input), 1, "input {i} reused another result");
			assert_eq!(cache.len(), i + 2);
		}
	}

	#[test]
	fn replays_warnings() {
		let cache = JsonLdContextCache::new();
		let env = TestEnvironment::default();
		for expected in 1..=2 {
			process(&env, Some(&cache), &Input::default()).unwrap();
			assert_eq!(env.warnings(), expected);
		}
		assert_eq!(env.loads(), 1);
	}

	#[test]
	fn does_not_cache_failures() {
		let cache = JsonLdContextCache::new();
		let env = TestEnvironment::default();
		let input = Input {
			local: context(r#""https://example.com/missing.jsonld""#),
			..Input::default()
		};
		for _ in 0..2 {
			assert!(process(&env, Some(&cache), &input).is_err());
		}
		assert_eq!(env.loads(), 2);
		assert!(cache.is_empty());
	}

	#[test]
	fn evicts_oldest_results() {
		let cache = JsonLdContextCache::with_capacity(1);
		let other = Input {
			base_url: Some(iri!("https://example.com/base")),
			..Input::default()
		};
		let env = TestEnvironment::default();
		for input in [&Input::default(), &other, &Input::default()] {
			process(&env, Some(&cache), input).unwrap();
		}
		assert_eq!(env.loads(), 3);
		assert_eq!(cache.len(), 1);
	}

	#[test]
	fn zero_capacity_stores_nothing() {
		let cache = JsonLdContextCache::with_capacity(0);
		assert_eq!(check(&cache, &Input::default()), 2);
		assert!(cache.is_empty());
	}

	#[test]
	fn clear_removes_results() {
		let cache = JsonLdContextCache::new();
		check(&cache, &Input::default());
		cache.clear();
		assert!(cache.is_empty());
		assert_eq!(check(&cache, &Input::default()), 1);
	}

	#[test]
	fn skips_intermediate_document_locations() {
		let cache = JsonLdContextCache::new();
		let env = TestEnvironment::default();
		let expanded = Arc::new(JsonLdExpandedDocument::default());
		let location =
			JsonLdBacktraceBuilder::new().file(JsonLdSourceFileRef::expanded(None, &expanded));
		let input = Input::default();
		for _ in 0..2 {
			block_on(input.local.process_with(
				JsonLdCachedEnvironment::new((&env).into_async_environment(), &cache),
				None,
				&input.active,
				input.options,
				location,
			))
			.unwrap();
		}
		assert_eq!(env.loads(), 2);
		assert!(cache.is_empty());
	}
}
