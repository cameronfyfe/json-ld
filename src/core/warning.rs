use langtag::InvalidLangTag;
use rdf_syntax::BlankIdBuf;

#[derive(Debug, thiserror::Error)]
pub enum JsonLdWarning {
	#[error("keyword-like term `{0}`")]
	KeywordLikeTerm(String),

	#[error("keyword-like value `{0}`")]
	KeywordLikeValue(String),

	#[error("malformed IRI `{0}`")]
	MalformedIri(String),

	#[error("empty term")]
	EmptyTerm,

	#[error("blank node identifier `{0}` used as property")]
	BlankNodeIdProperty(BlankIdBuf),

	#[error("invalid language tag `{0}`: {1}")]
	MalformedLanguageTag(String, InvalidLangTag<String>),
}

// `InvalidLangTag` does not implement `Clone`, so this cannot be derived.
impl Clone for JsonLdWarning {
	fn clone(&self) -> Self {
		match self {
			Self::KeywordLikeTerm(term) => Self::KeywordLikeTerm(term.clone()),
			Self::KeywordLikeValue(value) => Self::KeywordLikeValue(value.clone()),
			Self::MalformedIri(iri) => Self::MalformedIri(iri.clone()),
			Self::EmptyTerm => Self::EmptyTerm,
			Self::BlankNodeIdProperty(id) => Self::BlankNodeIdProperty(id.clone()),
			Self::MalformedLanguageTag(tag, InvalidLangTag(invalid)) => {
				Self::MalformedLanguageTag(tag.clone(), InvalidLangTag(invalid.clone()))
			}
		}
	}
}

pub fn ignore_warnings(_: JsonLdWarning) {}
