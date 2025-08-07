import React, { useState } from 'react';

function App() {
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [sources, setSources] = useState([]);
  const [uploadStatus, setUploadStatus] = useState(null);

  
  const handleFileChange = (event) => {
    setSelectedFiles(Array.from(event.target.files));
  };
const handleUpload = async () => {
  if (selectedFiles.length === 0) {
    setUploadStatus("Please select at least one file.");
    return;
  }

  const formData = new FormData();
  selectedFiles.forEach((file) => {
    formData.append('files', file); // this name must match FastAPI
  });

  try {
    const res = await fetch('/upload', {
      method: 'POST',
      body: formData,
      // DON'T set Content-Type here — browser will add it with boundary
    });

    if (!res.ok) {
      const errorText = await res.text();
      throw new Error(errorText || `HTTP ${res.status}`);
    }

    const data = await res.json();
    setUploadStatus(`Uploaded ${data.ingested || 0} document(s)`);
  } catch (err) {
    setUploadStatus(`Upload failed: ${err.message}`);
  }
};


  const handleAsk = async () => {
    if (!question.trim()) return;
    setAnswer('');
    setSources([]);
    try {
      const res = await fetch('/query', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question }),
      });
      const data = await res.json();
      setAnswer(data.answer);
      setSources(data.sources);
    } catch (err) {
      setAnswer(`Error: ${err}`);
    }
  };

  return (
    <div style={{ maxWidth: 800, margin: '0 auto', padding: '2rem' }}>
      <h1>Offline RAG Demo</h1>
      <section style={{ marginBottom: '2rem' }}>
        <h2>Upload Documents</h2>
        <input type="file" multiple onChange={handleFileChange} />
        <button onClick={handleUpload} style={{ marginLeft: '1rem' }}>Upload</button>
        {uploadStatus && <p>{uploadStatus}</p>}
      </section>
      <section>
        <h2>Ask a Question</h2>
        <textarea
          rows="3"
          style={{ width: '100%', resize: 'vertical' }}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Enter your question..."
        ></textarea>
        <button onClick={handleAsk} style={{ marginTop: '1rem' }}>Ask</button>
        {answer && (
          <div style={{ marginTop: '1rem' }}>
            <h3>Answer</h3>
            <p>{answer}</p>
            {sources.length > 0 && (
              <div>
                <h4>Sources</h4>
                <ul>
                  {sources.map((src, idx) => (
                    <li key={idx}>{src}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}

export default App;