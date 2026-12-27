export type SearchMode = "hybrid" | "visual" | "text";

export interface ProductItem {
  id: string;
  title: string;
  productDisplayName?: string;
  domain?: string;
  source?: string;
  gender: string;
  masterCategory: string;
  subCategory: string;
  articleType: string;
  baseColour: string;
  usage: string;
  season: string;
  image_url: string;
  score?: number;
  rank?: number;
}

export interface SearchResponse {
  latency_ms: number;
  backend: string;
  visual_engine?: string;
  mode: SearchMode;
  catalog_mode: string;
  detected_colour?: string | null;
  detected_label?: string | null;
  detected_in_catalog?: boolean | null;
  empty_reason?: string | null;
  count: number;
  results: ProductItem[];
}

export interface MismatchSignal {
  score: number;
  note: string;
}

export interface MismatchResponse {
  alignment_score: number;
  cosine_similarity: number;
  threshold: number;
  verdict: "MATCH" | "BORDERLINE" | "MISMATCH";
  summary: string;
  signals: {
    semantic: MismatchSignal;
    category: MismatchSignal;
    colour: MismatchSignal;
  };
  product: {
    id: string;
    title: string;
    articleType: string;
    baseColour: string;
  };
}

export interface MetricBlock {
  model_name?: string;
  experiment?: string;
  catalog_size?: number;
  text_to_image?: {
    "recall@1": number;
    "recall@5": number;
    "recall@10": number;
    "mrr@10": number;
  };
  image_to_text?: {
    "recall@1": number;
    "recall@5": number;
    "recall@10": number;
    "mrr@10": number;
  };
  visual_search_articleType?: {
    "hit@1": number;
    "precision@5": number;
  };
  mismatch_detection?: {
    overall?: {
      roc_auc: number;
      pr_auc: number;
      best_f1: number;
      best_threshold: number;
    };
    mean_cosine_by_type?: {
      positive?: number;
      hard_negative?: number;
      easy_negative?: number;
    };
  };
  training_config?: {
    epochs: number;
    effective_batch_size: number;
    learning_rate: number;
    unfreeze_top_layers: number;
  };
}

export interface TrainingEpoch {
  epoch: number;
  train_loss: number;
  val_text_to_image: {
    "recall@1": number;
    "recall@5": number;
    "mrr@10": number;
  };
}

export interface PerDomainRetrieval {
  "recall@1": number;
  "recall@5": number;
  "recall@10": number;
  "mrr@10": number;
  count: number;
}

export interface MultiDomainEvalBlock {
  text_to_image: {
    "recall@1": number;
    "recall@5": number;
    "recall@10": number;
    "mrr@10": number;
  };
  image_to_text: {
    "recall@1": number;
    "recall@5": number;
    "recall@10": number;
    "mrr@10": number;
  };
  visual_search_articleType: {
    "hit@1": number;
    "precision@5": number;
  };
  per_domain: Record<string, PerDomainRetrieval>;
  mismatch_detection: {
    overall: {
      roc_auc: number;
      pr_auc: number;
      best_f1: number;
      best_threshold: number;
    };
    hard_negative_roc_auc?: number;
    cross_domain_roc_auc?: number;
    mean_cosine_by_type?: {
      positive?: number;
      hard_negative?: number;
      easy_negative?: number;
    };
  };
}

export interface MultiDomainMetricsReport {
  model_name: string;
  experiment: string;
  catalog_size: number;
  train_size: number;
  val_size: number;
  test_size: number;
  domain_counts: Record<string, number>;
  training_config?: {
    epochs: number;
    effective_batch_size: number;
    learning_rate: number;
    unfreeze_top_layers: number;
    trainable_params?: number;
    total_params?: number;
    skipped_nan_batches?: number;
  };
  elapsed_seconds: number;
  zero_shot: MultiDomainEvalBlock;
  finetuned: MultiDomainEvalBlock;
  training_history: (TrainingEpoch & { elapsed_seconds?: number })[];
}

export interface MetricsPayload {
  is_preview: boolean;
  mode: string;
  note?: string;
  baseline: MetricBlock | null;
  finetuned: MetricBlock | null;
  training_history: TrainingEpoch[] | null;
  multidomain?: MultiDomainMetricsReport | null;
}

export interface HealthPayload {
  status: string;
  mode: string;
  backend: string;
  catalog_size: number;
  has_baseline_metrics: boolean;
  has_finetuned_metrics: boolean;
  model_name: string;
}
