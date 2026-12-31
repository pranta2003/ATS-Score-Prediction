"""Build data/skills_vocab.txt from curated seed skills + C5 JD technical/domain terms."""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ats.adapters import get_adapter

CURATED_SKILLS = [
    # Programming Languages
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "go", "golang", "rust",
    "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "perl", "bash", "shell",
    "powershell", "sql", "pl/sql", "t-sql", "dart", "elixir", "haskell", "lua", "groovy",
    "vba", "sas", "julia", "solidity", "objective-c",
    # Web / Frontend / Mobile
    "html", "html5", "css", "css3", "sass", "scss", "tailwind css", "bootstrap", "react",
    "react native", "angular", "vue.js", "next.js", "nuxt.js", "svelte", "redux", "webpack",
    "vite", "jquery", "ajax", "graphql", "rest api", "restful apis", "soap", "websockets",
    "grpc", "json", "xml", "yaml", "flutter", "android", "ios", "ui/ux", "figma",
    "adobe xd", "sketch", "responsive design", "accessibility", "wcag",
    # Backend / Frameworks
    "node.js", "express.js", "django", "flask", "fastapi", "spring", "spring boot",
    "hibernate", "asp.net", ".net", ".net core", "ruby on rails", "laravel", "symfony",
    "gin", "microservices", "serverless", "event-driven architecture", "celery", "rabbitmq",
    "apache kafka", "kafka", "redis", "memcached", "nginx", "apache",
    # Data Science / ML / AI
    "machine learning", "deep learning", "natural language processing", "computer vision",
    "reinforcement learning", "generative ai", "large language models", "llm", "rag",
    "pytorch", "tensorflow", "keras", "scikit-learn", "xgboost", "lightgbm", "catboost",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly", "statsmodels",
    "hugging face", "transformers", "sentence-transformers", "spacy", "nltk", "opencv",
    "langchain", "llamaindex", "mlflow", "kubeflow", "weights & biases", "feature engineering",
    "hyperparameter tuning", "a/b testing", "statistical modeling", "hypothesis testing",
    "time series", "forecasting", "clustering", "classification", "regression",
    "recommendation systems", "anomaly detection", "topic modeling", "embeddings",
    # Data Engineering / BI / Databases
    "postgresql", "mysql", "sqlite", "oracle", "sql server", "mariadb", "mongodb",
    "cassandra", "dynamodb", "couchdb", "neo4j", "elasticsearch", "opensearch", "pinecone",
    "faiss", "snowflake", "bigquery", "redshift", "databricks", "apache spark", "pyspark",
    "hadoop", "hive", "apache airflow", "airflow", "dbt", "etl", "elt", "data warehousing",
    "data modeling", "data pipelines", "data governance", "data quality", "tableau",
    "power bi", "looker", "qlik", "excel", "google sheets", "ssrs", "ssis",
    # Cloud / DevOps / Infrastructure
    "aws", "azure", "google cloud", "aws lambda", "aws ec2", "aws s3", "aws rds",
    "aws ecs", "aws eks", "aws iam", "cloudformation", "terraform", "ansible", "pulumi",
    "docker", "kubernetes", "helm", "istio", "jenkins", "github actions", "gitlab ci",
    "circleci", "travis ci", "ci/cd", "git", "github", "gitlab", "bitbucket", "linux",
    "unix", "ubuntu", "centos", "red hat", "prometheus", "grafana", "datadog", "splunk",
    "new relic", "elk stack", "nagios", "load balancing", "cdn", "dns", "tcp/ip", "vpn",
    # Security / Compliance
    "cybersecurity", "cloud security", "network security", "application security",
    "zero trust", "siem", "soc", "iam", "oauth", "oauth2", "jwt", "saml", "sso", "rbac",
    "penetration testing", "vulnerability assessment", "threat modeling", "incident response",
    "encryption", "ssl/tls", "firewall", "ids/ips", "iso 27001", "soc 2", "gdpr", "hipaa",
    "pci-dss", "nist", "owasp", "devsecops",
    # Testing / QA
    "pytest", "unittest", "junit", "testng", "selenium", "cypress", "playwright",
    "jest", "mocha", "postman", "jmeter", "loadrunner", "tdd", "bdd", "unit testing",
    "integration testing", "end-to-end testing", "regression testing", "test automation",
    "quality assurance", "qa",
    # Product / Agile / Management / Operations / Retail / Finance / HR
    "agile", "scrum", "kanban", "jira", "confluence", "asana", "trello", "notion",
    "project management", "product management", "program management", "stakeholder management",
    "roadmap planning", "risk management", "change management", "budgeting", "forecasting",
    "financial modeling", "accounting", "accounts payable", "accounts receivable",
    "general ledger", "reconciliation", "cash reconciliation", "auditing", "taxation",
    "gaap", "ifrs", "quickbooks", "sap", "erp", "crm", "salesforce", "hubspot", "zendesk",
    "customer service", "customer support", "client relationship management", "account management",
    "business development", "lead generation", "b2b sales", "b2c sales", "negotiation",
    "merchandising", "inventory management", "supply chain", "logistics", "procurement",
    "vendor management", "point of sale", "staff scheduling", "store operations",
    "loss prevention", "visual merchandising", "retail operations", "kpi tracking",
    "digital marketing", "seo", "sem", "google analytics", "social media marketing",
    "content marketing", "email marketing", "copywriting", "market research",
    "human resources", "talent acquisition", "recruiting", "onboarding", "payroll",
    "employee relations", "performance management", "hris", "workday",
    "microsoft office", "microsoft word", "microsoft powerpoint", "microsoft outlook",
    "technical writing", "documentation", "public speaking", "cross-functional collaboration",
    # Additional Cloud / Infra / Data / ML / Dev / Business / Domain terms
    "aws glue", "aws athena", "aws emr", "aws sqs", "aws sns", "aws dynamodb", "aws cloudwatch",
    "aws step functions", "aws api gateway", "aws route 53", "aws cloudfront", "aws fargate",
    "azure devops", "azure data factory", "azure synapse", "azure ml", "azure functions",
    "google cloud storage", "cloud run", "cloud functions", "vertex ai", "pub/sub",
    "apache flink", "apache beam", "apache nifi", "apache superset", "presto", "trino",
    "clickhouse", "duckdb", "delta lake", "iceberg", "feast", "great expectations",
    "apache superset", "metabase", "redash", "streamlit", "gradio", "fastapi", "pydantic",
    "sqlalchemy", "alembic", "celery", "uvicorn", "gunicorn", "fastapi", "tornado",
    "spring cloud", "spring security", "maven", "gradle", "npm", "yarn", "pnpm", "pip",
    "poetry", "conda", "virtualenv", "docker compose", "openshift", "rancher", "nomad",
    "consul", "vault", "packer", "vagrant", "chef", "puppet", "saltstack", "argocd",
    "flux", "spinnaker", "sonarqube", "nexus", "artifactory", "jfrog", "veracode", "snyk",
    "burp suite", "metasploit", "wireshark", "nessus", "qualys", "crowdstrike", "okta",
    "active directory", "ldap", "kerberos", "tls", "pki", "kms", "waf", "ddos",
    "soc 1", "fedramp", "ccpa", "ferpa", "sox", "finra", "aml", "kyc",
    "bayesian statistics", "causal inference", "uplift modeling", "survival analysis",
    "linear programming", "convex optimization", "monte carlo simulation", "operations research",
    "computer architecture", "operating systems", "distributed systems", "concurrency",
    "multithreading", "caching", "sharding", "partitioning", "replication", "cap theorem",
    "system design", "domain-driven design", "design patterns", "oop", "functional programming",
    "clean architecture", "solid principles", "code review", "refactoring", "observability",
    "distributed tracing", "opentelemetry", "jaeger", "zipkin", "sentry", "pagerduty",
    "incident management", "sre", "sla", "slo", "sli", "capacity planning", "disaster recovery",
    "financial analysis", "variance analysis", "p&l management", "cost accounting", "bookkeeping",
    "invoicing", "collections", "credit analysis", "portfolio management", "valuation",
    "dcf", "m&a", "due diligence", "treasury", "fx", "derivatives", "bloomberg terminal",
    "supply chain management", "demand planning", "warehouse management", "wms", "tms",
    "six sigma", "lean manufacturing", "kaizen", "5s", "root cause analysis", "iso 9001",
    "osha", "quality control", "spc", "cad", "autocad", "solidworks", "catia", "revit",
    "gis", "arcgis", "qgis", "photoshop", "illustrator", "indesign", "premiere pro",
    "after effects", "blender", "unity", "unreal engine", "shopify", "wordpress", "drupal",
    "magento", "woocommerce", "stripe", "paypal", "google ads", "facebook ads", "meta ads",
    "hubspot crm", "marketo", "pardot", "mailchimp", "klaviyo", "intercom", "freshdesk",
    "servicenow", "bmc remedy", "splunk enterprise", "dynatrace", "appdynamics",
    "clinical trials", "ehr", "emr", "hl7", "fhir", "icd-10", "cpt coding", "pharmacology",
    "patient care", "triage", "case management", "curriculum development", "instructional design",
    "lms", "e-learning", "grant writing", "fundraising", "donor relations", "event planning",
    "contract negotiation", "vendor onboarding", "rfp", "sow", "kpi reporting", "okr",
    "executive reporting", "presentation skills", "client onboarding", "customer retention",
    "churn analysis", "cohort analysis", "funnel optimization", "conversion rate optimization",
]

GENERIC_BLOCKLIST = {
    "years", "year", "synthetic", "senior", "junior", "description", "hiring", "strongly",
    "related", "field", "computer", "science", "experience", "degree", "bachelor",
    "master", "preferred", "required", "responsibilities", "requirements", "qualifications",
    "company", "team", "work", "working", "role", "position", "candidate", "skills",
    "ability", "knowledge", "understanding", "strong", "excellent", "good", "great",
    "including", "using", "across", "within", "multiple", "various", "new", "high",
    "business", "engineering", "software", "developer", "engineer", "analyst", "manager",
    "equal", "opportunity", "employer", "sexual", "orientation", "gender", "identity",
    "national", "origin", "veteran", "status", "disability", "race", "color", "religion",
    "benefits", "salary", "compensation", "remote", "hybrid", "onsite", "full", "time",
    "part", "job", "apply", "please", "resume", "cv", "contact", "email", "phone",
    "and", "the", "for", "with", "you", "are", "all", "any", "can", "not", "but",
    "out", "use", "has", "had", "was", "who", "may", "per", "via", "non", "etc",
    "inc", "llc", "ltd", "one", "two", "day", "end", "way", "see", "get", "set",
}

TECH_TOKEN_RE = re.compile(r"\b[a-z][a-z0-9+#.\-/]{1,28}\b")


def main() -> None:
    vocab: set[str] = {s.strip().lower() for s in CURATED_SKILLS if s.strip()}

    df = get_adapter("c5").load()
    jds = df["jd_text"].drop_duplicates().tolist()

    # Mine domain/technical tokens from C5 JDs that contain special tech chars (+, #, ., /)
    # or uppercase acronyms in original text (e.g. AWS, SQL, API, ETL, CRM, ERP, KPI)
    special_counts: Counter[str] = Counter()
    acronym_counts: Counter[str] = Counter()
    for jd in jds:
        for tok in TECH_TOKEN_RE.findall(jd.lower()):
            if any(c in tok for c in ("+", "#", "/", ".")) and not tok.endswith(".") and len(tok) >= 2:
                if not any(ch.isdigit() for ch in tok[:1]) and tok not in GENERIC_BLOCKLIST:
                    special_counts[tok] += 1
        for acr in re.findall(r"\b[A-Z][A-Z0-9]{1,7}\b", jd):
            low = acr.lower()
            if low not in GENERIC_BLOCKLIST and low not in {"us", "uk", "eu", "id", "hr", "it", "or", "an", "in", "to", "of", "on", "at", "by", "as", "is"}:
                acronym_counts[low] += 1

    for term, cnt in special_counts.items():
        if cnt >= 3 and len(vocab) < 1800:
            vocab.add(term)
    for term, cnt in acronym_counts.items():
        if cnt >= 5 and len(vocab) < 1800:
            vocab.add(term)

    # Remove any accidental generic words
    vocab = {t for t in vocab if t not in GENERIC_BLOCKLIST and len(t) >= 2}
    sorted_vocab = sorted(vocab)

    out_path = PROJECT_ROOT / "data" / "skills_vocab.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sorted_vocab) + "\n", encoding="utf-8")
    print(f"Wrote {len(sorted_vocab)} terms to {out_path}")


if __name__ == "__main__":
    main()
