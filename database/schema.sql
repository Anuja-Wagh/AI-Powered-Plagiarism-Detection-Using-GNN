CREATE DATABASE IF NOT EXISTS plagiarism CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE plagiarism;

CREATE TABLE IF NOT EXISTS users (
  id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(255) NOT NULL UNIQUE,
  password_hash VARCHAR(100) NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS documents (
  id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT NOT NULL,
  filename VARCHAR(255) NOT NULL,
  language VARCHAR(8) NULL,
  content LONGTEXT NOT NULL,
  char_count INT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS reports (
  id INT AUTO_INCREMENT PRIMARY KEY,
  document_id INT NOT NULL,
  plagiarism_percent FLOAT NOT NULL,
  ai_probability FLOAT NOT NULL,
  language VARCHAR(8) NULL,
  result JSON NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS matches (
  id INT AUTO_INCREMENT PRIMARY KEY,
  report_id INT NOT NULL,
  sentence_idx INT NOT NULL,
  sentence TEXT NOT NULL,
  source VARCHAR(255),
  matched_text TEXT,
  similarity FLOAT NOT NULL,
  match_type VARCHAR(20) NOT NULL,
  FOREIGN KEY (report_id) REFERENCES reports(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Registry of reference corpora (files live in data/corpus/<name>.<lang>.txt)
CREATE TABLE IF NOT EXISTS reference_sources (
  id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  dataset ENUM('PAN11','JRC-Acquis','Europarl','Wikipedia','OPUS','Uploaded') NOT NULL,
  language VARCHAR(8),
  notes VARCHAR(255)
) ENGINE=InnoDB;

INSERT INTO reference_sources (name, dataset, language, notes) VALUES
 ('pan11','PAN11','en','External plagiarism detection corpus'),
 ('jrc','JRC-Acquis','en','EU legislation, parallel in 20+ languages'),
 ('europarl','Europarl','en','European Parliament proceedings'),
 ('wikipedia','Wikipedia','en','Wikipedia dumps'),
 ('opus','OPUS','en','Parallel corpora collection');
