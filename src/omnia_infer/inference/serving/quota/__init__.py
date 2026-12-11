"""Tenants' quotas on the gateway's side (D24): pure, the stdlib, ``core`` and ``client`` only
(L16), and never the coordinator's ledger (L15).

    terms.py    the omnia.quota.v1 messages (TenantTerms, Spent, TenantLease, LeaseRequest,
                Grant, LeaseReply), Priority, Limit, QuotaPaths, QUOTA_WIRE
    bucket.py   TokenBucket, DailyAllowance: so many a minute, so many a UTC day
    source.py   QuotaSource, ImmediateQuotaSource: where allowances are leased; OverQuota,
                ModelNotAllowed: why a request is refused
    gate.py     QuotaGate, Admission: a request admitted only against allowances held
    usage.py    Usage, UsageTap: what a reply used, read from the reply
"""

from omnia_infer.inference.serving.quota.bucket import DailyAllowance, TokenBucket
from omnia_infer.inference.serving.quota.gate import Admission, QuotaGate
from omnia_infer.inference.serving.quota.source import (
    ImmediateQuotaSource,
    ModelNotAllowed,
    OverQuota,
    QuotaSource,
)
from omnia_infer.inference.serving.quota.terms import (
    QUOTA_WIRE,
    Grant,
    LeaseReply,
    LeaseRequest,
    Limit,
    Priority,
    QuotaPaths,
    Spent,
    TenantLease,
    TenantTerms,
)
from omnia_infer.inference.serving.quota.usage import Usage, UsageTap

__all__ = ["QUOTA_WIRE", "Admission", "DailyAllowance", "Grant", "ImmediateQuotaSource",
           "LeaseReply", "LeaseRequest", "Limit", "ModelNotAllowed", "OverQuota", "Priority",
           "QuotaGate", "QuotaPaths", "QuotaSource", "Spent", "TenantLease", "TenantTerms",
           "TokenBucket", "Usage", "UsageTap"]
