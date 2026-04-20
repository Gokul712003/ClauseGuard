"""
ClauseGuard — domain knowledge base.

Three things live here and nothing else:

1. CONTRACT_TYPE_KEYWORDS
   Lowercase phrase -> ContractType mapping used by the CLI to auto-detect
   the contract category when --contract-type is omitted.

2. StandardClause / StandardClauseSet
   Per-clause reference data: what balanced language looks like, phrases
   that are red flags, and the risk profile if the clause is absent
   entirely. Wrapped into a StandardClauseSet per contract category.

3. STANDARDS + CRITICAL_CLAUSES_BY_TYPE
   The populated dicts. Agent 2 (DeviationScorer) loads STANDARDS;
   Agent 3 (AbsenceDetector) loads CRITICAL_CLAUSES_BY_TYPE.

Design notes:
- Pure data. No I/O, no LLM calls, no Pydantic — these are frozen
  dataclasses so mutation at runtime is a programmer error, not a
  silent bug.
- Descriptions are intentionally CONSERVATIVE. The phrase
  "commonly accepted commercial practice" is doing real work: this
  file is not legal advice and the renderer footer says so. When in
  doubt we describe the shape of a balanced clause rather than
  making specific legal claims.
- Red-flag phrases listed here are fragments to look for in raw
  contract text (lowercase substring match is enough for the CLI's
  quick-scan; Agent 2 does the real deviation reasoning via the LLM).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from clauseguard.models.schemas import ClauseType, ContractType


# ---------------------------------------------------------------------------
# 1. CONTRACT_TYPE_KEYWORDS — auto-detection lookup
# ---------------------------------------------------------------------------

CONTRACT_TYPE_KEYWORDS: dict[str, ContractType] = {
    # --- SPONSORSHIP ---
    "sponsorship agreement": ContractType.SPONSORSHIP,
    "sponsorship": ContractType.SPONSORSHIP,
    "sponsor": ContractType.SPONSORSHIP,
    "title sponsor": ContractType.SPONSORSHIP,
    "presenting sponsor": ContractType.SPONSORSHIP,
    "official sponsor": ContractType.SPONSORSHIP,
    "event sponsorship": ContractType.SPONSORSHIP,
    "endorsement agreement": ContractType.SPONSORSHIP,

    # --- MANUFACTURING ---
    "manufacturing agreement": ContractType.MANUFACTURING,
    "manufacturing services": ContractType.MANUFACTURING,
    "contract manufacturer": ContractType.MANUFACTURING,
    "supply agreement": ContractType.MANUFACTURING,
    "co-packing": ContractType.MANUFACTURING,
    "private label": ContractType.MANUFACTURING,
    "toll manufacturing": ContractType.MANUFACTURING,
    "finished goods": ContractType.MANUFACTURING,

    # --- LICENSE ---
    "license agreement": ContractType.LICENSE,
    "licensing agreement": ContractType.LICENSE,
    "patent license": ContractType.LICENSE,
    "trademark license": ContractType.LICENSE,
    "software license": ContractType.LICENSE,
    "licensed technology": ContractType.LICENSE,
    "royalty": ContractType.LICENSE,
    "licensor": ContractType.LICENSE,

    # --- FRANCHISE ---
    "franchise agreement": ContractType.FRANCHISE,
    "franchisee": ContractType.FRANCHISE,
    "franchisor": ContractType.FRANCHISE,
    "franchise disclosure": ContractType.FRANCHISE,
    "area development agreement": ContractType.FRANCHISE,
    "master franchise": ContractType.FRANCHISE,
    "franchise fee": ContractType.FRANCHISE,

    # --- EMPLOYMENT ---
    "employment agreement": ContractType.EMPLOYMENT,
    "offer letter": ContractType.EMPLOYMENT,
    "at-will employment": ContractType.EMPLOYMENT,
    "severance": ContractType.EMPLOYMENT,
    "executive employment": ContractType.EMPLOYMENT,
    "restrictive covenant": ContractType.EMPLOYMENT,
    "non-compete and non-solicitation": ContractType.EMPLOYMENT,

    # --- NDA ---
    "non-disclosure agreement": ContractType.NDA,
    "nondisclosure agreement": ContractType.NDA,
    "confidentiality agreement": ContractType.NDA,
    "mutual nda": ContractType.NDA,
    "one-way nda": ContractType.NDA,
    "proprietary information agreement": ContractType.NDA,
    "confidential disclosure agreement": ContractType.NDA,

    # --- SERVICE ---
    "services agreement": ContractType.SERVICE,
    "service agreement": ContractType.SERVICE,
    "master services agreement": ContractType.SERVICE,
    "statement of work": ContractType.SERVICE,
    "professional services": ContractType.SERVICE,
    "consulting agreement": ContractType.SERVICE,
    "independent contractor agreement": ContractType.SERVICE,

    # --- OTHER (catch-all common commercial forms) ---
    "joint venture": ContractType.OTHER,
    "strategic alliance": ContractType.OTHER,
    "collaboration agreement": ContractType.OTHER,
    "distribution agreement": ContractType.OTHER,
    "reseller agreement": ContractType.OTHER,
}


# ---------------------------------------------------------------------------
# 2. Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StandardClause:
    """Reference data for a single clause type within a contract category."""

    clause_type: ClauseType
    fair_standard: str
    red_flags: list[str] = field(default_factory=list)
    missing_risk: str = ""


@dataclass(frozen=True, slots=True)
class StandardClauseSet:
    """The full per-category reference set Agent 2 compares clauses against."""

    contract_type: ContractType
    clauses: dict[ClauseType, StandardClause]

    def get(self, clause_type: ClauseType) -> StandardClause | None:
        """Return the StandardClause for `clause_type`, or None if none is
        defined for this contract category (e.g. WARRANTY inside an NDA)."""
        return self.clauses.get(clause_type)


def _build_set(
    contract_type: ContractType,
    clauses: list[StandardClause],
) -> StandardClauseSet:
    """Helper: turn a flat list of StandardClause into a set keyed by clause_type.
    Enforces no duplicate clause_type per category."""
    keyed: dict[ClauseType, StandardClause] = {}
    for c in clauses:
        if c.clause_type in keyed:
            raise ValueError(
                f"Duplicate clause_type {c.clause_type} in {contract_type} standards."
            )
        keyed[c.clause_type] = c
    return StandardClauseSet(contract_type=contract_type, clauses=keyed)


# ---------------------------------------------------------------------------
# 3a. STANDARDS — per-contract-type reference clauses
# ---------------------------------------------------------------------------

# ---- SPONSORSHIP ------------------------------------------------------------
# Red-flag examples calibrated against the Allied Esports / Newegg sponsorship
# agreement (Exhibit 10.34): §14.4 fee lock-in, §12.2 ALL-CAPS consequential-
# damages exclusion, §13.3 asymmetric press-release control, §5.1/§6.1
# non-exclusive IP license when sponsor paid for exclusivity.
_SPONSORSHIP = _build_set(
    ContractType.SPONSORSHIP,
    [
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "Either party may terminate for material breach after written "
                "notice and a cure period of 15-30 days, and either party may "
                "terminate for convenience with reasonable advance notice "
                "(commonly 60-90 days) or on defined event-cancellation triggers."
            ),
            red_flags=[
                "only sponsor may terminate",
                "only the counterparty may terminate for convenience",
                "no cure period",
                "terminate immediately without notice",
                "automatic renewal",
                "evergreen term",
            ],
            missing_risk=(
                "Without clear termination rights, the sponsored party can walk "
                "away (or refuse to) without recourse, stranding the sponsor's "
                "committed spend."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Liability is mutually capped at a reasonable multiple of fees "
                "paid under the contract, with carve-outs for indemnification "
                "obligations, confidentiality breaches, gross negligence and "
                "wilful misconduct. Consequential-damages waivers are mutual."
            ),
            red_flags=[
                "consequential damages",                       # flag any waiver — check mutuality
                "in no event shall",
                "liability shall not exceed",
                "capped at fees paid",                         # low cap
                "all caps",                                    # ALL-CAPS blanket waivers (Newegg §12.2 pattern)
                "one-way indemnity",
            ],
            missing_risk=(
                "Without a liability clause, the sponsor is exposed to uncapped "
                "damages from counterparty failure or event cancellation."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.IP_OWNERSHIP,
            fair_standard=(
                "Each party retains ownership of its pre-existing IP and brand "
                "assets. Any co-created sponsorship materials are owned by the "
                "party that funded them, with a royalty-free licence back to "
                "the other for contract-related use."
            ),
            red_flags=[
                "non-exclusive license",                      # Allied §5.1/§6.1 pattern
                "perpetual license",
                "worldwide royalty-free",
                "all intellectual property shall vest",
                "work made for hire",                         # not standard in sponsorship
                "assigns all right title and interest",
            ],
            missing_risk=(
                "Silence on IP lets the counterparty claim or sub-license the "
                "sponsor's brand beyond the event scope."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.NON_COMPETE,
            fair_standard=(
                "If present, limited to the specific product or event category "
                "and bounded in time (typically the contract term plus 6-12 "
                "months) and geography."
            ),
            red_flags=[
                "perpetual",
                "worldwide",
                "all categories",
                "any competitive product",
                "five years",
            ],
            missing_risk=(
                "Without a non-compete, the counterparty may simultaneously "
                "sponsor direct competitors, diluting exclusivity value."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.PAYMENT_TERMS,
            fair_standard=(
                "Milestone-based or quarterly payments with net-30 terms, a "
                "documented late-payment interest rate, and a CPI or agreed-"
                "schedule adjustment mechanism for multi-year contracts."
            ),
            red_flags=[
                "no adjustment",                               # Allied §14.4 fee lock-in
                "shall remain fixed",
                "lock-in",
                "first two contract years",                    # Allied §14.4 phrasing
                "net 90",
                "net 120",
                "non-refundable",
            ],
            missing_risk=(
                "Undefined payment terms produce disputes over timing and "
                "invite unilateral rate changes."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Good-faith negotiation first, then mediation or arbitration "
                "under a recognised body in a neutral venue, with a carve-out "
                "for injunctive relief in court."
            ),
            red_flags=[
                "sole and exclusive jurisdiction",
                "binding arbitration",                         # flag to check neutrality
                "waiver of jury trial",
                "class action waiver",
                "one-party chooses venue",
            ],
            missing_risk=(
                "Without a dispute clause, any conflict defaults to the "
                "counterparty's home courts, raising cost and risk."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Mutual confidentiality for business terms, with standard "
                "carve-outs (public information, independently developed, "
                "required by law) and a term of 2-5 years post-termination. "
                "Publicity/press-release rights require both parties' consent."
            ),
            red_flags=[
                "without consent",                             # check direction of asymmetry
                "sole discretion",                             # press-release asymmetry (Allied §13.3)
                "perpetual confidentiality",
                "no carve-outs",
                "may issue press release",                     # check if unilateral
            ],
            missing_risk=(
                "Deal terms can be disclosed to competitors; neither party "
                "has recourse against uncoordinated announcements."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.INDEMNIFICATION,
            fair_standard=(
                "Mutual indemnification for third-party claims arising from "
                "each party's own acts, IP warranties, and breach of "
                "representations, with reasonable defence and control-of-"
                "defence provisions."
            ),
            red_flags=[
                "one-way indemnification",
                "sponsor shall indemnify",                     # if the indemnity runs only one way
                "full indemnification",
                "including consequential damages",
                "no cap on indemnification",
            ],
            missing_risk=(
                "Without indemnification, the sponsor bears third-party "
                "claims arising from the sponsored party's content or conduct."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard=(
                "A mutually neutral jurisdiction, or the jurisdiction where "
                "the event or primary performance occurs."
            ),
            red_flags=[
                "exclusive jurisdiction of",
                "laws of",                                    # check for counterparty-favouring venue
            ],
            missing_risk=(
                "Disputes fall to a default jurisdiction that may be "
                "expensive or hostile for the sponsor."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.FORCE_MAJEURE,
            fair_standard=(
                "Symmetrical suspension or termination rights for events "
                "beyond either party's reasonable control, with prompt notice "
                "and mitigation obligations; defined pandemic, governmental "
                "action, and venue-closure triggers."
            ),
            red_flags=[
                "no refund",
                "fees remain payable",
                "sponsor waives",
                "act of god",                                  # check if defined
            ],
            missing_risk=(
                "Event cancellation (weather, pandemic, regulatory) leaves "
                "the sponsor on the hook for fees with no recourse."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.EXCLUSIVITY,
            fair_standard=(
                "Category exclusivity for the sponsor within a defined "
                "product category, geography, and contract term. Any carve-"
                "outs for existing counterparty relationships are listed by "
                "name."
            ),
            red_flags=[
                "non-exclusive",                               # Allied §5.1/§6.1
                "subject to existing agreements",
                "counterparty may sponsor",
                "other sponsors",
            ],
            missing_risk=(
                "Without exclusivity, competitors may attach to the same "
                "event, destroying the sponsorship's marketing value."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.WARRANTY,
            fair_standard=(
                "Each party warrants authority to enter the contract, "
                "non-infringement of its contributed materials, and the "
                "counterparty warrants delivery of the promised event/"
                "inventory as described."
            ),
            red_flags=[
                "as is",
                "no warranties of any kind",
                "disclaims all warranties",
            ],
            missing_risk=(
                "Sponsor has no recourse if the sponsored event/inventory "
                "fails to match its description."
            ),
        ),
    ],
)

# ---- MANUFACTURING ---------------------------------------------------------
# Reference reviewed: Stremick's / Premier Nutrition Manufacturing Agreement
# (an amendment form — standards below describe a full manufacturing agreement,
# not amendment-only patterns).
_MANUFACTURING = _build_set(
    ContractType.MANUFACTURING,
    [
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "Termination for material breach with a cure period (commonly "
                "30-60 days), for insolvency, and for convenience with long "
                "lead notice (commonly 6-12 months) reflecting capacity and "
                "inventory commitments."
            ),
            red_flags=[
                "immediate termination",
                "without cause at any time",
                "30 days notice",                              # short relative to capacity planning
                "no transition assistance",
            ],
            missing_risk=(
                "Supply disruption: the customer cannot unwind capacity "
                "commitments or migrate production in an orderly fashion."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Mutual liability cap tied to amounts paid in the preceding "
                "12 months, with carve-outs for IP indemnity, product-safety "
                "claims, confidentiality, and gross negligence/wilful "
                "misconduct."
            ),
            red_flags=[
                "liability limited to invoice",
                "no liability for product defects",
                "consumer claims excluded",
                "consequential damages",
            ],
            missing_risk=(
                "The customer bears uncapped exposure for contaminated, "
                "defective, or non-conforming product."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.WARRANTY,
            fair_standard=(
                "Manufacturer warrants goods conform to agreed specifications, "
                "are free of defects in materials and workmanship, and are "
                "produced in compliance with applicable food-safety / "
                "regulatory requirements for the product category."
            ),
            red_flags=[
                "as is",
                "no implied warranties",
                "fitness for a particular purpose",            # flag if disclaimed
                "warranty limited to replacement",
            ],
            missing_risk=(
                "Non-conforming or unsafe product has no contractual remedy; "
                "recall costs and regulatory fines fall on the customer."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.PAYMENT_TERMS,
            fair_standard=(
                "Net-30 or net-45 payment on delivery or milestone, with "
                "documented late-interest, defined price-adjustment mechanism "
                "for raw-material cost changes, and minimum-order commitments "
                "sized to capacity reservation."
            ),
            red_flags=[
                "prices subject to change",
                "without notice",
                "take or pay",
                "minimum commitment",                          # check if reasonable
                "non-refundable deposit",
            ],
            missing_risk=(
                "Unpredictable costs and unclear payment triggers invite "
                "disputes, late fees, and supply stoppage."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.INDEMNIFICATION,
            fair_standard=(
                "Manufacturer indemnifies for product-liability claims arising "
                "from its manufacturing and for IP infringement of its "
                "processes; customer indemnifies for its supplied "
                "specifications, formulations, and trademarks."
            ),
            red_flags=[
                "one-way indemnification",
                "customer shall indemnify",                    # for manufacturer defects
                "no duty to defend",
            ],
            missing_risk=(
                "Product-liability claims have no clear cost-bearer, exposing "
                "both parties to litigation without recourse."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.FORCE_MAJEURE,
            fair_standard=(
                "Mutual suspension for events beyond reasonable control, with "
                "defined labour, raw-material, and regulatory triggers, a "
                "requirement to mitigate, and a termination right if the "
                "event continues beyond an agreed period (commonly 90-180 "
                "days)."
            ),
            red_flags=[
                "indefinite suspension",
                "no obligation to mitigate",
                "labour disputes excluded",
            ],
            missing_risk=(
                "Supply is interrupted indefinitely without a defined exit, "
                "or penalties apply despite uncontrollable events."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.IP_OWNERSHIP,
            fair_standard=(
                "Customer retains ownership of its formulations, trademarks, "
                "and specifications. Manufacturer retains ownership of its "
                "general manufacturing know-how and improvements thereto not "
                "specific to customer's products."
            ),
            red_flags=[
                "manufacturer shall own",
                "joint ownership",
                "improvements shall vest",                     # check direction
                "perpetual license to customer formulations",
            ],
            missing_risk=(
                "Customer's recipes or brand assets may leak into the "
                "manufacturer's general offering or competitor products."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Mutual confidentiality for formulations, specifications, "
                "pricing and customer information, with standard carve-outs "
                "and a multi-year post-termination tail."
            ),
            red_flags=[
                "one-way confidentiality",
                "no restriction after termination",
                "general industry knowledge",                  # too-broad carve-out
            ],
            missing_risk=(
                "Formulations and supply terms leak to competitors, "
                "eroding the customer's competitive position."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Escalation to senior executives, then mediation or "
                "arbitration in a neutral venue, with injunctive relief "
                "preserved for IP and confidentiality breaches."
            ),
            red_flags=[
                "manufacturer's home court",
                "no arbitration",
                "jury trial waiver",
            ],
            missing_risk=(
                "Disputes over product quality or supply commitments default "
                "to counterparty's preferred forum."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard=(
                "A commercially neutral jurisdiction or the state/country of "
                "primary manufacturing. Avoids states unfamiliar to either "
                "party's operations."
            ),
            red_flags=[
                "exclusive jurisdiction of",
            ],
            missing_risk=(
                "Default jurisdiction determined by filing party, often the "
                "stronger-armed counterparty."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.EXCLUSIVITY,
            fair_standard=(
                "Where applicable, category or product-specific exclusivity "
                "with defined volume minimums and a reasonable term; carve-"
                "outs for existing customers listed by name."
            ),
            red_flags=[
                "exclusive supply",                            # flag to check symmetry
                "all future products",
                "right of first refusal",
            ],
            missing_risk=(
                "Capacity is diverted to competitors, or minimums are unmet "
                "without penalty clarity."
            ),
        ),
    ],
)

# ---- LICENSE ---------------------------------------------------------------
_LICENSE = _build_set(
    ContractType.LICENSE,
    [
        StandardClause(
            clause_type=ClauseType.IP_OWNERSHIP,
            fair_standard=(
                "Licensor retains all right, title and interest in the "
                "licensed IP. Licensee receives a defined-scope licence "
                "(exclusive/non-exclusive, territory, field-of-use, term) "
                "and an option (not obligation) to own improvements it funds."
            ),
            red_flags=[
                "all improvements shall be owned by licensor",
                "assigns all rights",
                "perpetual irrevocable",
                "sub-licensable without consent",
            ],
            missing_risk=(
                "Ambiguity over what is licensed invites scope disputes and "
                "future infringement claims."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.PAYMENT_TERMS,
            fair_standard=(
                "Royalty or fixed fee tied to licensee's use, with clear "
                "reporting obligations, audit rights (with reasonable notice "
                "and cost-shift for material shortfalls), and defined minimum "
                "guarantees where applicable."
            ),
            red_flags=[
                "royalty on gross revenue",                   # often inflates base
                "no audit rights",
                "minimum royalty",                             # check size relative to market
                "payments accelerate on termination",
            ],
            missing_risk=(
                "Licensor has no way to verify royalties; licensee has no "
                "predictability on cost."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "Termination for material breach (with cure), insolvency, "
                "change of control of licensee, and defined IP-loss events. "
                "Sell-off period (commonly 90-180 days) on termination for "
                "inventory the licensee has already produced."
            ),
            red_flags=[
                "terminate without cure",
                "immediate termination for any breach",
                "no sell-off",
                "licensee's rights survive termination",      # check scope
            ],
            missing_risk=(
                "Licensor cannot recapture IP on licensee misuse; licensee "
                "loses investment without a wind-down."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.WARRANTY,
            fair_standard=(
                "Licensor warrants ownership and non-infringement of the "
                "licensed IP to its knowledge. Licensee warrants use within "
                "the licensed scope."
            ),
            red_flags=[
                "no warranties",
                "as is",
                "disclaims non-infringement",
            ],
            missing_risk=(
                "Licensee may pay for IP that turns out to be infringing, "
                "with no contractual remedy."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard=(
                "Commonly the licensor's jurisdiction; neutrality valuable "
                "for international deals."
            ),
            red_flags=[
                "sole and exclusive jurisdiction of",
            ],
            missing_risk=(
                "IP enforcement in an unfamiliar forum becomes costly or "
                "impractical."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Mutual cap tied to fees paid; carve-outs for IP indemnity "
                "and confidentiality breach."
            ),
            red_flags=[
                "no liability for ip claims",
                "consequential damages excluded both ways",    # check symmetry
            ],
            missing_risk=(
                "Uncapped exposure on both sides for IP infringement or "
                "misuse claims."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.INDEMNIFICATION,
            fair_standard=(
                "Licensor indemnifies licensee against third-party IP "
                "infringement claims (with customary control-of-defence "
                "rights and remedy alternatives — procure licence, modify, "
                "or terminate with refund)."
            ),
            red_flags=[
                "licensee shall indemnify licensor",           # for licensor's IP
                "no duty to defend",
                "licensor may terminate without refund",
            ],
            missing_risk=(
                "Licensee bears full cost of defending third-party claims "
                "over IP it merely licensed."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.EXCLUSIVITY,
            fair_standard=(
                "Clearly labelled exclusive / non-exclusive / sole, with "
                "defined territory and field of use; minimums and use-it-"
                "or-lose-it conversion rights for exclusives."
            ),
            red_flags=[
                "exclusive worldwide",                         # check for minimums
                "no minimums",
                "right to sublicense",                         # scope check
            ],
            missing_risk=(
                "Licensor locks up IP without corresponding commercial "
                "commitment, or licensee's exclusivity is eroded silently."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Mutual confidentiality for technical and commercial "
                "information with standard carve-outs."
            ),
            red_flags=[
                "one-way confidentiality",
                "perpetual",                                   # without carve-outs
            ],
            missing_risk="Licensed know-how leaks outside the licensed scope.",
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Arbitration in a neutral venue with injunctive-relief "
                "carve-out for IP claims."
            ),
            red_flags=[
                "waiver of jury trial",
                "class action waiver",
            ],
            missing_risk="IP disputes default to costly home-court litigation.",
        ),
        StandardClause(
            clause_type=ClauseType.FORCE_MAJEURE,
            fair_standard=(
                "Suspends performance obligations (including royalty "
                "minimums where appropriate) for genuine uncontrollable "
                "events, with notice and mitigation duties."
            ),
            red_flags=[
                "royalties continue during force majeure",
            ],
            missing_risk=(
                "Licensee faces minimum-royalty penalties during events "
                "outside its control."
            ),
        ),
    ],
)

# ---- FRANCHISE -------------------------------------------------------------
_FRANCHISE = _build_set(
    ContractType.FRANCHISE,
    [
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "Franchisor may terminate for defined material defaults (non-"
                "payment, brand-standard violations, closure) with notice and "
                "a cure period proportionate to the breach. Franchisee may "
                "terminate for material franchisor breach with cure."
            ),
            red_flags=[
                "terminate at will",
                "immediate termination",
                "no cure",
                "franchisee waives right to cure",
                "post-termination payments accelerate",
            ],
            missing_risk=(
                "Franchisee's substantial upfront investment can be "
                "forfeited arbitrarily, or franchisor cannot remove bad "
                "operators from the system."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.PAYMENT_TERMS,
            fair_standard=(
                "Initial franchise fee, ongoing royalty percentage, and "
                "advertising-fund contribution are all individually stated "
                "with clear calculation bases. Audit rights for both parties."
            ),
            red_flags=[
                "royalty may be adjusted",                     # without ceiling
                "ad fund at franchisor's sole discretion",
                "mandatory purchases at franchisor's price",
                "late fees compound",
            ],
            missing_risk=(
                "Franchisee cannot model unit economics; franchisor cannot "
                "enforce consistent royalty collection."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.IP_OWNERSHIP,
            fair_standard=(
                "Franchisor owns all trade marks, trade dress, and system "
                "IP. Franchisee receives a non-exclusive, non-transferable "
                "licence limited to the franchised location(s) and term."
            ),
            red_flags=[
                "franchisee may register trademarks",
                "franchisee may modify system",
                "improvements owned by franchisee",
            ],
            missing_risk=(
                "Brand dilution across inconsistent locations, or franchisee "
                "claiming ownership of system improvements it develops."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.NON_COMPETE,
            fair_standard=(
                "In-term exclusivity (franchisee does not operate a competing "
                "business) and a post-term non-compete bounded in time "
                "(commonly 1-2 years), geography (radius from location), and "
                "activity (same concept) — subject to enforceability limits "
                "in the applicable jurisdiction."
            ),
            red_flags=[
                "nationwide non-compete",
                "worldwide",
                "five years",
                "any food and beverage business",              # overly broad activity scope
            ],
            missing_risk=(
                "Franchisee exits and immediately opens a copycat concept "
                "using learned system knowledge."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard=(
                "Franchisor's home jurisdiction, tempered by state franchise "
                "relationship laws that may override choice-of-law on "
                "termination and renewal."
            ),
            red_flags=[
                "franchisee waives state franchise law protections",
            ],
            missing_risk="Ambiguity over which jurisdiction's franchise-law protections apply.",
        ),
        StandardClause(
            clause_type=ClauseType.INDEMNIFICATION,
            fair_standard=(
                "Franchisee indemnifies franchisor for claims arising from "
                "its operations; franchisor indemnifies franchisee for "
                "third-party IP infringement claims against the system marks."
            ),
            red_flags=[
                "franchisee indemnifies for system-wide claims",
                "no indemnity for ip infringement",
            ],
            missing_risk=(
                "Franchisee bears claims arising from system-level "
                "franchisor decisions it cannot control."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Franchisor liability capped at fees paid by the franchisee "
                "in the preceding 12 months, with carve-outs for "
                "indemnification and gross negligence."
            ),
            red_flags=[
                "no liability of franchisor under any circumstance",
                "franchisee bears all operational risk",
            ],
            missing_risk="Franchisee has no recourse for franchisor's system failures.",
        ),
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Franchisee keeps system manuals and operational know-how "
                "confidential during and after the term."
            ),
            red_flags=[
                "franchisor may disclose franchisee financials",
            ],
            missing_risk="System know-how escapes to competitors on franchisee exit.",
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Mediation then arbitration in franchisor's home jurisdiction "
                "is common; injunctive relief preserved."
            ),
            red_flags=[
                "franchisee waives class action",
                "franchisee waives jury trial",
                "arbitration in distant venue",
            ],
            missing_risk="Litigation defaults to the costlier forum for franchisee.",
        ),
        StandardClause(
            clause_type=ClauseType.EXCLUSIVITY,
            fair_standard=(
                "Franchisee receives a defined protected territory where "
                "franchisor will not open or authorise another unit of the "
                "same concept; reserved rights (non-traditional channels, "
                "e-commerce) stated explicitly."
            ),
            red_flags=[
                "no protected territory",
                "franchisor reserves all channels",
                "franchisor may open adjacent units",
            ],
            missing_risk=(
                "Franchisee's customer base is cannibalised by franchisor-"
                "authorised neighbours or channels."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.WARRANTY,
            fair_standard=(
                "Franchisor warrants authority to license the system marks; "
                "disclaims guarantees of profitability (expected and "
                "standard)."
            ),
            red_flags=[
                "franchisee waives reliance on disclosures",
            ],
            missing_risk="Franchisee cannot rely on franchisor representations about the system.",
        ),
        StandardClause(
            clause_type=ClauseType.FORCE_MAJEURE,
            fair_standard=(
                "Royalties may be suspended or reduced during prolonged "
                "force-majeure events affecting operation of the franchised "
                "unit (e.g. governmental closure)."
            ),
            red_flags=[
                "royalties continue regardless",
            ],
            missing_risk="Franchisee pays royalties on closed units during mandated closures.",
        ),
    ],
)

# ---- EMPLOYMENT ------------------------------------------------------------
_EMPLOYMENT = _build_set(
    ContractType.EMPLOYMENT,
    [
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "At-will employment (where jurisdiction allows), with "
                "defined severance for termination without cause and a "
                "clear 'for cause' definition (gross misconduct, material "
                "breach, conviction of serious crime)."
            ),
            red_flags=[
                "cause includes any breach",
                "no severance",
                "termination at employer's sole discretion with cause",
                "forfeit vested equity",
            ],
            missing_risk=(
                "Employee has no predictable exit economics; employer has "
                "no clear grounds to separate poor performers."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.NON_COMPETE,
            fair_standard=(
                "Post-employment non-compete limited in time (commonly 6-12 "
                "months), geography, and activity; many jurisdictions require "
                "consideration and limit enforceability for lower-wage "
                "employees."
            ),
            red_flags=[
                "two years",                                   # check jurisdiction
                "worldwide",
                "any competitive activity",
                "no consideration",
                "five years",
            ],
            missing_risk=(
                "Employer's investment in employee development walks out "
                "the door to a direct competitor immediately."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Employee protects employer confidential information during "
                "and after employment, with standard carve-outs for publicly "
                "available information and whistleblower protections."
            ),
            red_flags=[
                "perpetual",                                   # without whistleblower carve-out
                "no whistleblower exception",
                "includes general knowledge and skills",
            ],
            missing_risk="Trade secrets leak to competitors on employee departure.",
        ),
        StandardClause(
            clause_type=ClauseType.IP_OWNERSHIP,
            fair_standard=(
                "Work-for-hire assignment of inventions conceived within "
                "the scope of employment, with carve-outs for inventions "
                "made on employee's own time and resources (as required by "
                "state statute in applicable jurisdictions)."
            ),
            red_flags=[
                "all inventions during employment",            # too broad
                "no carve-out for own time",
                "including inventions before employment",
            ],
            missing_risk="Employer cannot reliably commercialise employee-created IP.",
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard=(
                "Employee's work-location state/country, reflecting local "
                "wage-and-hour and employment-protection regimes."
            ),
            red_flags=[
                "choice of law adverse to employee",
                "foreign jurisdiction for local employee",
            ],
            missing_risk="Employee loses statutory protections of their work location.",
        ),
        StandardClause(
            clause_type=ClauseType.PAYMENT_TERMS,
            fair_standard=(
                "Salary, bonus targets, equity grants, and benefits stated "
                "with review cadence and clear payment schedule; deductions "
                "limited to those required or authorised by law."
            ),
            red_flags=[
                "bonus at sole discretion",                   # always; flag if the only compensation
                "salary may be reduced",
                "clawback on voluntary departure",
            ],
            missing_risk="Total compensation is uncertain and unverifiable.",
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Employer indemnifies employee for acts within scope of "
                "employment; employee liability limited to wilful misconduct "
                "or gross negligence."
            ),
            red_flags=[
                "employee liable for company losses",
                "personal liability",
            ],
            missing_risk="Employee bears personal exposure for ordinary business decisions.",
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Arbitration where enforceable and permitted; many "
                "jurisdictions now limit mandatory arbitration for "
                "discrimination and harassment claims."
            ),
            red_flags=[
                "mandatory arbitration for all claims",
                "class action waiver",
                "jury trial waiver",
            ],
            missing_risk="Disputes default to employer's preferred forum without employee input.",
        ),
        StandardClause(
            clause_type=ClauseType.INDEMNIFICATION,
            fair_standard=(
                "Employer indemnifies officers and directors consistent with "
                "applicable corporate law; D&O coverage referenced."
            ),
            red_flags=[
                "no indemnification",
                "employee indemnifies employer",
            ],
            missing_risk="Officers/directors bear personal legal-defence costs for role-related claims.",
        ),
    ],
)

# ---- NDA ------------------------------------------------------------------
_NDA = _build_set(
    ContractType.NDA,
    [
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Mutual (or one-way, as appropriate) obligation to protect "
                "confidential information marked or reasonably identifiable "
                "as such; standard carve-outs (public, independently "
                "developed, already known, required by law with notice) and "
                "a defined term (commonly 2-5 years)."
            ),
            red_flags=[
                "perpetual confidentiality",
                "no carve-outs",
                "all information is confidential",             # no marking/identification
                "includes residual knowledge",
                "one-way disclosure",                         # flag if deal is meant to be mutual
            ],
            missing_risk=(
                "The very purpose of the NDA fails — receiving party has no "
                "binding obligation."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard=(
                "Jurisdiction of the disclosing party or a mutually agreed "
                "neutral forum."
            ),
            red_flags=[
                "receiving party's choice",
            ],
            missing_risk="Disclosing party cannot efficiently enforce against breach.",
        ),
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "Terminates on written notice or at expiration of the defined "
                "term, with confidentiality obligations surviving for a "
                "stated tail period and return/destruction of materials."
            ),
            red_flags=[
                "no return obligation",
                "no destruction certification",
                "no survival of obligations",
            ],
            missing_risk="Confidential materials remain with receiving party indefinitely after relationship ends.",
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Injunctive relief available (irreparable harm acknowledged) "
                "in addition to damages; arbitration optional and neutral."
            ),
            red_flags=[
                "damages are sole remedy",                     # blocks injunctive relief
                "no injunctive relief",
            ],
            missing_risk=(
                "Disclosing party cannot stop ongoing misuse — only sue after "
                "the damage is done."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.IP_OWNERSHIP,
            fair_standard=(
                "No transfer of ownership or license of IP is implied by "
                "disclosure; residual rights are explicitly not granted."
            ),
            red_flags=[
                "receiving party receives license",
                "residuals clause",                            # check scope
            ],
            missing_risk=(
                "Disclosure is misread as granting a license to use the "
                "disclosed IP."
            ),
        ),
        StandardClause(
            clause_type=ClauseType.NON_COMPETE,
            fair_standard=(
                "If present, narrowly scoped to the specific opportunity "
                "discussed, time-bounded, and mutually imposed where "
                "appropriate."
            ),
            red_flags=[
                "broad non-compete",                           # beyond NDA scope
                "extends to all business lines",
            ],
            missing_risk="Evaluation NDA becomes de facto non-compete without consideration.",
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Liability for breach capped at a reasonable amount or tied "
                "to actual damages; injunctive relief preserved."
            ),
            red_flags=[
                "unlimited liability",
                "liquidated damages",                         # check if calibrated
            ],
            missing_risk="Uncapped exposure for inadvertent breach chills information sharing.",
        ),
    ],
)

# ---- SERVICE --------------------------------------------------------------
_SERVICE = _build_set(
    ContractType.SERVICE,
    [
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "Termination for material breach (with cure), for convenience "
                "with reasonable notice (commonly 30-90 days), and for "
                "insolvency. Transition-assistance obligations for "
                "customer-affecting services."
            ),
            red_flags=[
                "immediate termination",
                "no transition assistance",
                "fees accelerate on termination",
                "no convenience termination",
            ],
            missing_risk="Customer cannot migrate off a failing provider in an orderly way.",
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Mutual liability cap tied to fees paid in the preceding 12 "
                "months with carve-outs for confidentiality, indemnification, "
                "IP infringement, gross negligence and wilful misconduct."
            ),
            red_flags=[
                "provider liability limited to one month fees",
                "consequential damages both ways",             # check symmetry
                "no liability for data loss",
            ],
            missing_risk="Customer bears uncapped exposure for provider failure.",
        ),
        StandardClause(
            clause_type=ClauseType.PAYMENT_TERMS,
            fair_standard=(
                "Net-30 payment against invoices, late-payment interest, a "
                "clearly defined fee schedule, and a rate-change mechanism "
                "requiring advance notice for multi-year engagements."
            ),
            red_flags=[
                "prices may be changed at any time",
                "late fees compound monthly",
                "non-refundable advance payment",
                "minimum commitment",
            ],
            missing_risk="Unpredictable cost and stop-work risk on invoice disputes.",
        ),
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Mutual protection of business and technical information "
                "shared for performance, with standard carve-outs and a "
                "multi-year post-termination tail; specific treatment for "
                "personal data where applicable."
            ),
            red_flags=[
                "provider may use customer data",              # beyond service delivery
                "data used for service improvement",           # check if anonymised and opt-out
                "perpetual no carve-outs",
            ],
            missing_risk="Customer information leaks to competitors or is reused without consent.",
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard=(
                "Customer's jurisdiction, the provider's jurisdiction, or a "
                "neutral commercial venue — negotiated based on relative "
                "bargaining power."
            ),
            red_flags=[
                "provider's home court for all disputes",
            ],
            missing_risk="Customer faces litigation in a distant forum.",
        ),
        StandardClause(
            clause_type=ClauseType.WARRANTY,
            fair_standard=(
                "Provider warrants services will be performed in a "
                "workmanlike manner, consistent with industry standards, "
                "and will materially conform to the statement of work."
            ),
            red_flags=[
                "services provided as is",
                "no warranty of any kind",
                "no service-level warranty",
            ],
            missing_risk="Customer has no contractual remedy for sub-standard work.",
        ),
        StandardClause(
            clause_type=ClauseType.INDEMNIFICATION,
            fair_standard=(
                "Provider indemnifies customer against third-party IP "
                "infringement claims arising from the services and from "
                "provider's own negligence. Customer indemnifies provider "
                "for customer-supplied content and instructions."
            ),
            red_flags=[
                "no ip indemnity",
                "customer indemnifies for all claims",
            ],
            missing_risk="Third-party claims arising from services have no clear cost-bearer.",
        ),
        StandardClause(
            clause_type=ClauseType.FORCE_MAJEURE,
            fair_standard=(
                "Mutual suspension for genuine uncontrollable events with "
                "notice, mitigation, and a termination right after a "
                "prolonged period (commonly 30-90 days)."
            ),
            red_flags=[
                "fees continue during force majeure",
                "no termination right",
            ],
            missing_risk="Customer keeps paying for services the provider is not delivering.",
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Escalation to named executives, then mediation or "
                "arbitration in a neutral venue, with injunctive relief "
                "preserved for confidentiality and IP."
            ),
            red_flags=[
                "provider's home venue arbitration",
                "jury trial waiver",
            ],
            missing_risk="Disputes default to counterparty's preferred forum.",
        ),
        StandardClause(
            clause_type=ClauseType.IP_OWNERSHIP,
            fair_standard=(
                "Customer owns deliverables / work product; provider retains "
                "ownership of pre-existing tools and generalised "
                "methodologies and grants customer a licence to use them "
                "as embedded in the deliverables."
            ),
            red_flags=[
                "provider owns all work product",
                "joint ownership of deliverables",
                "customer licenses deliverables back from provider",
            ],
            missing_risk=(
                "Customer pays for deliverables it cannot freely use; or "
                "provider's generalised know-how is erroneously assigned."
            ),
        ),
    ],
)

# ---- OTHER ----------------------------------------------------------------
_OTHER = _build_set(
    ContractType.OTHER,
    [
        StandardClause(
            clause_type=ClauseType.TERMINATION,
            fair_standard=(
                "Termination for material breach with a cure period and for "
                "convenience with reasonable notice; clear wind-down and "
                "surviving-obligations language."
            ),
            red_flags=[
                "immediate termination",
                "one-party termination right only",
                "no cure period",
            ],
            missing_risk="Parties cannot cleanly exit; obligations become perpetual by default.",
        ),
        StandardClause(
            clause_type=ClauseType.LIABILITY,
            fair_standard=(
                "Mutual cap on direct damages, mutual waiver of "
                "consequential damages with reasonable carve-outs "
                "(indemnity, confidentiality, IP, gross negligence)."
            ),
            red_flags=[
                "one-way liability cap",
                "consequential damages excluded only for one party",
                "capped at one month fees",
            ],
            missing_risk="Exposure to uncapped damages from any contractual breach.",
        ),
        StandardClause(
            clause_type=ClauseType.GOVERNING_LAW,
            fair_standard="A neutral or mutually chosen jurisdiction.",
            red_flags=[
                "sole and exclusive jurisdiction of",
            ],
            missing_risk="Default jurisdiction determined by filing party.",
        ),
        StandardClause(
            clause_type=ClauseType.DISPUTE_RESOLUTION,
            fair_standard=(
                "Good-faith negotiation, then mediation/arbitration in a "
                "neutral venue, with injunctive relief preserved."
            ),
            red_flags=[
                "jury trial waiver",
                "class action waiver",
            ],
            missing_risk="Disputes default to costly home-court litigation.",
        ),
        StandardClause(
            clause_type=ClauseType.CONFIDENTIALITY,
            fair_standard=(
                "Mutual confidentiality with standard carve-outs and a "
                "defined term."
            ),
            red_flags=[
                "one-way confidentiality",
                "perpetual without carve-outs",
            ],
            missing_risk="Business information leaks without remedy.",
        ),
        StandardClause(
            clause_type=ClauseType.FORCE_MAJEURE,
            fair_standard=(
                "Mutual suspension for genuine uncontrollable events with "
                "notice and mitigation duties."
            ),
            red_flags=[
                "no mitigation obligation",
                "fees continue during force majeure",
            ],
            missing_risk="Uncontrollable events leave one side paying while the other does not perform.",
        ),
    ],
)


# ---------------------------------------------------------------------------
# 3b. STANDARDS — the registry Agent 2 loads
# ---------------------------------------------------------------------------

STANDARDS: dict[ContractType, StandardClauseSet] = {
    ContractType.SPONSORSHIP: _SPONSORSHIP,
    ContractType.MANUFACTURING: _MANUFACTURING,
    ContractType.LICENSE: _LICENSE,
    ContractType.FRANCHISE: _FRANCHISE,
    ContractType.EMPLOYMENT: _EMPLOYMENT,
    ContractType.NDA: _NDA,
    ContractType.SERVICE: _SERVICE,
    ContractType.OTHER: _OTHER,
}


# ---------------------------------------------------------------------------
# 4. CRITICAL_CLAUSES_BY_TYPE — the checklist Agent 3 loads
# ---------------------------------------------------------------------------

CRITICAL_CLAUSES_BY_TYPE: dict[ContractType, list[ClauseType]] = {
    ContractType.SPONSORSHIP: [
        ClauseType.TERMINATION,
        ClauseType.LIABILITY,
        ClauseType.PAYMENT_TERMS,
        ClauseType.IP_OWNERSHIP,
        ClauseType.CONFIDENTIALITY,
        ClauseType.INDEMNIFICATION,
    ],
    ContractType.MANUFACTURING: [
        ClauseType.TERMINATION,
        ClauseType.LIABILITY,
        ClauseType.WARRANTY,
        ClauseType.PAYMENT_TERMS,
        ClauseType.INDEMNIFICATION,
        ClauseType.FORCE_MAJEURE,
    ],
    ContractType.NDA: [
        ClauseType.CONFIDENTIALITY,
        ClauseType.GOVERNING_LAW,
        ClauseType.TERMINATION,
        ClauseType.DISPUTE_RESOLUTION,
    ],
    ContractType.EMPLOYMENT: [
        ClauseType.TERMINATION,
        ClauseType.NON_COMPETE,
        ClauseType.CONFIDENTIALITY,
        ClauseType.IP_OWNERSHIP,
        ClauseType.GOVERNING_LAW,
    ],
    ContractType.LICENSE: [
        ClauseType.IP_OWNERSHIP,
        ClauseType.PAYMENT_TERMS,
        ClauseType.TERMINATION,
        ClauseType.WARRANTY,
        ClauseType.GOVERNING_LAW,
    ],
    ContractType.FRANCHISE: [
        ClauseType.TERMINATION,
        ClauseType.PAYMENT_TERMS,
        ClauseType.IP_OWNERSHIP,
        ClauseType.NON_COMPETE,
        ClauseType.GOVERNING_LAW,
        ClauseType.INDEMNIFICATION,
    ],
    ContractType.SERVICE: [
        ClauseType.TERMINATION,
        ClauseType.LIABILITY,
        ClauseType.PAYMENT_TERMS,
        ClauseType.CONFIDENTIALITY,
        ClauseType.GOVERNING_LAW,
    ],
    ContractType.OTHER: [
        ClauseType.TERMINATION,
        ClauseType.LIABILITY,
        ClauseType.GOVERNING_LAW,
    ],
}


__all__ = [
    "CONTRACT_TYPE_KEYWORDS",
    "StandardClause",
    "StandardClauseSet",
    "STANDARDS",
    "CRITICAL_CLAUSES_BY_TYPE",
]
