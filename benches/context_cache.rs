//! Compares context processing and expansion with and without a
//! `JsonLdContextCache`.
//!
//! Run with `cargo bench --bench context_cache`.
//!
//! `contexts/credentials-v2.jsonld` is a copy of
//! <https://www.w3.org/ns/credentials/v2>, published under the
//! [W3C Software and Document License](https://www.w3.org/copyright/software-license/).
use std::{collections::HashMap, hint::black_box};

use criterion::{Criterion, criterion_group, criterion_main};
use futures::executor::block_on;
use json_ld::{
	JsonLdContext, JsonLdDocument, JsonLdExpandedDocument, JsonLdProcessor,
	algorithms::{
		AsyncJsonLdEnvironment, JsonLdCachedEnvironment, JsonLdContextCache, JsonLdEnvironment,
	},
	context::RawJsonLdProcessedContext,
	json_syntax::{JsonParse, JsonValue},
};
use rdf_syntax::{IriBuf, iri};

const CREDENTIALS_V2: &str = include_str!("contexts/credentials-v2.jsonld");

/// A credential using the credentials v2 context.
const CREDENTIAL: &str = r#"{
	"@context": [
		"https://www.w3.org/ns/credentials/v2",
		{ "@vocab": "https://example.com/vocab#" }
	],
	"id": "urn:uuid:58172aac-d8ba-11ed-83dd-0b3aef56cc33",
	"type": ["VerifiableCredential", "ExampleDegreeCredential"],
	"issuer": { "id": "did:example:issuer", "name": "Example University" },
	"validFrom": "2025-01-01T00:00:00Z",
	"credentialSubject": {
		"id": "did:example:subject",
		"degree": {
			"type": "ExampleBachelorDegree",
			"name": "Bachelor of Science and Arts"
		}
	}
}"#;

fn json(s: &str) -> JsonValue {
	JsonValue::parse_str(s).unwrap().0
}

/// A presentation embedding [`CREDENTIAL`], whose context is then processed
/// against the presentation's active context.
fn presentation() -> String {
	format!(
		r#"{{
			"@context": "https://www.w3.org/ns/credentials/v2",
			"type": "VerifiablePresentation",
			"holder": "did:example:holder",
			"verifiableCredential": [{CREDENTIAL}]
		}}"#
	)
}

fn loader() -> HashMap<IriBuf, JsonLdDocument> {
	let iri = iri!("https://www.w3.org/ns/credentials/v2").to_owned();
	let document = JsonLdDocument::new(Some(iri.clone()), None, json(CREDENTIALS_V2));
	HashMap::from([(iri, document)])
}

fn process_context(c: &mut Criterion) {
	let loader = loader();
	let context: JsonLdContext =
		json_syntax::from_value(json(r#""https://www.w3.org/ns/credentials/v2""#)).unwrap();

	let mut group = c.benchmark_group("process_context");
	group.bench_function("uncached", |b| {
		b.iter(|| black_box(process_with(&context, &loader)))
	});

	let cache = JsonLdContextCache::new();
	group.bench_function("cached", |b| {
		b.iter(|| {
			black_box(process_with(
				&context,
				JsonLdCachedEnvironment::new(&loader, &cache),
			))
		})
	});
	group.finish();
}

fn process_with(
	context: &JsonLdContext,
	env: impl AsyncJsonLdEnvironment,
) -> RawJsonLdProcessedContext {
	block_on(context.process(env, None)).unwrap().into_raw()
}

fn expand(c: &mut Criterion, name: &str, document: &str) {
	let loader = loader();
	let document = JsonLdDocument::new(None, None, json(document));

	let mut group = c.benchmark_group(name);
	group.bench_function("uncached", |b| {
		b.iter(|| black_box(expand_with(&document, &loader)))
	});

	let cache = JsonLdContextCache::new();
	group.bench_function("cached", |b| {
		b.iter(|| {
			black_box(expand_with(
				&document,
				JsonLdCachedEnvironment::new(&loader, &cache),
			))
		})
	});
	group.finish();
}

fn expand_with(document: &JsonLdDocument, env: impl JsonLdEnvironment) -> JsonLdExpandedDocument {
	document.expand(env).unwrap()
}

fn expand_credential(c: &mut Criterion) {
	expand(c, "expand_credential", CREDENTIAL)
}

fn expand_presentation(c: &mut Criterion) {
	expand(c, "expand_presentation", &presentation())
}

criterion_group!(
	benches,
	process_context,
	expand_credential,
	expand_presentation
);
criterion_main!(benches);
