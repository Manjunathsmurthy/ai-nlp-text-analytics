# How to Use AI NLP Text Analytics

## Introduction

The AI NLP Text Analytics system provides production-ready natural language processing capabilities:

- **Sentiment Analysis**: Classify text emotions and opinions
- **Entity Recognition**: Extract named entities (persons, organizations, locations)
- **Topic Modeling**: Discover hidden topics in document collections
- **Text Classification**: Categorize documents automatically
- **Language Detection**: Identify language of input text
- **Lemmatization & Tokenization**: Advanced text preprocessing

## Installation

```bash
pip install ai-nlp-text-analytics
```

## Quick Start

```python
from nlp_analytics import NLPAnalyzer

# Initialize analyzer
analyzer = NLPAnalyzer()

# Sentiment analysis
text = "This product is amazing!"
sentiment = analyzer.analyze_sentiment(text)
print(f"Sentiment: {sentiment}")  # positive, confidence: 0.95

# Named Entity Recognition
text = "Apple Inc. was founded by Steve Jobs in California."
entities = analyzer.extract_entities(text)
for entity in entities:
    print(f"{entity['text']}: {entity['label']}")
    # Apple Inc.: ORGANIZATION
    # Steve Jobs: PERSON
    # California: LOCATION

# Topic Modeling
documents = [
    "Machine learning is powerful",
    "Deep learning models",
    "Natural language processing"
]
topics = analyzer.extract_topics(documents, n_topics=2)
for topic_id, words in topics.items():
    print(f"Topic {topic_id}: {words}")
```

## Core Features

### Sentiment Analysis

```python
# Single text
result = analyzer.analyze_sentiment("I love this!", return_confidence=True)

# Batch processing
texts = ["Great!", "Terrible", "Neutral"]
results = analyzer.batch_sentiment(texts)
```

### Named Entity Recognition (NER)

```python
# Extract entities with types
entities = analyzer.extract_entities(text, entity_types=['PERSON', 'ORG'])

# Get entity relationships
relations = analyzer.extract_relations(text)
for rel in relations:
    print(f"{rel['entity1']} -> {rel['relation']} -> {rel['entity2']}")
```

### Text Classification

```python
# Pre-trained classifier
analyzer.load_model('spam_detector')
result = analyzer.classify("Click here to win $$$")  # spam

# Custom classification
analyzer.train_classifier(training_texts, labels)
predictions = analyzer.classify_batch(test_texts)
```

### Topic Modeling

```python
from nlp_analytics import TopicModeler

modeler = TopicModeler(algorithm='lda', n_topics=10)
modeler.fit(documents)

# Get topics
topics = modeler.get_topics()

# Get document-topic distribution
doc_topics = modeler.get_doc_topics(document_id=0)
```

## Configuration

```yaml
nlp:
  sentiment:
    model: "bert-base-uncased"
    threshold: 0.5
  
  ner:
    model: "xlm-roberta-large"
    confidence_threshold: 0.7
  
  topic_modeling:
    algorithm: "lda"
    n_topics: 10
    n_iterations: 100
  
  preprocessing:
    lowercase: true
    remove_stopwords: true
    lemmatize: true
```

## Advanced Features

- **Multi-language Support**: 100+ languages
- **Custom Models**: Train your own classifiers
- **Streaming Processing**: Handle real-time text streams
- **Dependency Parsing**: Extract syntactic structures
- **Word Embeddings**: Generate word vectors (Word2Vec, GloVe)
- **Text Summarization**: Abstractive and extractive summaries
- **Language Generation**: Generate text from templates

## Performance

- Sentiment Analysis: ~50ms per text (batch: 5K/sec)
- NER: ~100ms per text
- Topic Modeling: ~1 second for 1K documents
- Memory Usage: 2-4GB for standard models

## Best Practices

1. Preprocess text carefully (remove HTML, special chars)
2. Handle out-of-vocabulary words gracefully
3. Use appropriate models for your language/domain
4. Validate predictions on test set
5. Handle edge cases (empty text, very long text)
6. Cache model outputs when possible
7. Monitor prediction confidence scores
8. Update models periodically with new data

## Troubleshooting

**Issue**: Low sentiment accuracy
- Solution: Check text preprocessing, use domain-specific model

**Issue**: Out of memory
- Solution: Process texts in smaller batches, use quantized models

**Issue**: Slow inference
- Solution: Enable GPU, use lighter models, batch processing

## Support

- Check existing GitHub issues
- Create detailed issue reports
- Submit pull requests for improvements
- Follow contribution guidelines

## License

MIT License - See LICENSE file for details

---
