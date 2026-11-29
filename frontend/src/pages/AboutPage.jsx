import { useState } from 'react'
import { ArrowRight, BarChart3, Check, Edit3, Plus, Trash2, User, X } from 'lucide-react'
import { Link } from 'react-router-dom'
import { DEFAULT_TEAM_MEMBERS, TEAM_STORAGE_KEY } from '../config/projectConfig'

function loadStoredMembers() {
  try {
    const raw = localStorage.getItem(TEAM_STORAGE_KEY)
    if (!raw) return DEFAULT_TEAM_MEMBERS
    const parsed = JSON.parse(raw)
    if (Array.isArray(parsed)) {
      return parsed.map((item) => ({
        name: typeof item?.name === 'string' ? item.name : '',
        prn: typeof item?.prn === 'string' ? item.prn : '',
        role: typeof item?.role === 'string' ? item.role : '',
      }))
    }
  } catch {
    // Ignore storage read errors
  }
  return DEFAULT_TEAM_MEMBERS
}

export function AboutPage() {
  const [members, setMembers] = useState(loadStoredMembers)
  const [draftMembers, setDraftMembers] = useState(loadStoredMembers)
  const [editing, setEditing] = useState(false)

  const startEditing = () => {
    setDraftMembers(members.map((m) => ({ ...m })))
    setEditing(true)
  }

  const cancelEditing = () => {
    setDraftMembers(members.map((m) => ({ ...m })))
    setEditing(false)
  }

  const updateDraftField = (index, field, value) => {
    setDraftMembers((prev) => prev.map((m, idx) => (idx === index ? { ...m, [field]: value } : m)))
  }

  const addDraftMember = () => {
    setDraftMembers((prev) => [...prev, { name: '', prn: '', role: '' }])
  }

  const removeDraftMember = (index) => {
    setDraftMembers((prev) => prev.filter((_, idx) => idx !== index))
  }

  const saveChanges = () => {
    const cleaned = draftMembers.map((m) => ({
      name: m.name.trim(),
      prn: m.prn.trim(),
      role: m.role.trim(),
    }))
    setMembers(cleaned)
    try {
      localStorage.setItem(TEAM_STORAGE_KEY, JSON.stringify(cleaned))
    } catch {
      // Ignore storage write errors
    }
    setEditing(false)
  }

  return (
    <div>
      <section className="page-hero">
        <div className="container">
          <div className="eyebrow">
            <span className="eyebrow-bar" />
            Platform Overview
          </div>
          <h1>About CarbonWise</h1>
          <p>
            Understand Your Impact. Predict Your Footprint. Build a Greener Future.
          </p>
        </div>
      </section>

      <div className="container about-stack">
        <section id="problem" className="panel-box">
          <h2 style={{ marginBottom: '12px' }}>Problem Statement</h2>
          <p style={{ color: 'var(--text-muted)', lineHeight: 1.75, marginBottom: '24px' }}>
            Daily lifestyle habits—including commute mode, vehicle distance, air travel, diet, household heating energy, waste generation, recycling, and consumption—contribute to an individual&apos;s overall carbon emissions. CarbonWise estimates an individual&apos;s continuous carbon footprint (<code style={{ color: 'var(--cyan)' }}>CarbonEmission</code>) from 19 everyday lifestyle factors and breaks down key emission drivers clearly.
          </p>
          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
            <Link to="/predict" className="btn btn-primary">
              Calculate My Footprint
              <ArrowRight size={16} />
            </Link>
            <Link to="/analytics" className="btn btn-secondary">
              <BarChart3 size={16} />
              Explore Analytics
            </Link>
          </div>
        </section>

        <section id="team" className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h2>Project Team</h2>
              <p>Team members contributing to the CarbonWise platform</p>
            </div>
            {!editing && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={startEditing}>
                <Edit3 size={15} />
                Edit Team
              </button>
            )}
          </div>

          {editing ? (
            <div>
              {draftMembers.length === 0 ? (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.92rem', marginBottom: '16px' }}>
                  No team members listed yet. Click &ldquo;Add Member&rdquo; to create an entry.
                </p>
              ) : (
                <div className="team-edit-list">
                  {draftMembers.map((member, idx) => (
                    <div key={idx} className="team-edit-row">
                      <input
                        className="input-control"
                        aria-label={`Member ${idx + 1} Full Name`}
                        placeholder="Full Name"
                        value={member.name}
                        onChange={(e) => updateDraftField(idx, 'name', e.target.value)}
                      />
                      <input
                        className="input-control tabular"
                        aria-label={`Member ${idx + 1} PRN`}
                        placeholder="PRN"
                        value={member.prn}
                        onChange={(e) => updateDraftField(idx, 'prn', e.target.value)}
                      />
                      <input
                        className="input-control"
                        aria-label={`Member ${idx + 1} Role`}
                        placeholder="Role (Optional)"
                        value={member.role}
                        onChange={(e) => updateDraftField(idx, 'role', e.target.value)}
                      />
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        aria-label={`Remove Member ${idx + 1}`}
                        onClick={() => removeDraftMember(idx)}
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <div className="team-edit-actions">
                <button type="button" className="btn btn-secondary btn-sm" onClick={addDraftMember}>
                  <Plus size={15} />
                  Add Member
                </button>
                <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                  <button type="button" className="btn btn-ghost btn-sm" onClick={cancelEditing}>
                    <X size={15} />
                    Cancel
                  </button>
                  <button type="button" className="btn btn-primary btn-sm" onClick={saveChanges}>
                    <Check size={15} />
                    Save Changes
                  </button>
                </div>
              </div>
            </div>
          ) : members.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', margin: 0 }}>
              No team members added yet. Use &ldquo;Edit Team&rdquo; to add member details.
            </p>
          ) : (
            <div className="team-cards-grid">
              {members.map((member, idx) => {
                const hasName = Boolean(member.name)
                const hasPrn = Boolean(member.prn)
                const hasRole = Boolean(member.role)
                return (
                  <article key={idx} className="team-member-card">
                    <div className="team-card-top">
                      <span className="team-avatar" aria-hidden="true">
                        <User size={18} color="#16C784" />
                      </span>
                      <span className="team-slot-tag tabular">Member {String(idx + 1).padStart(2, '0')}</span>
                    </div>

                    <h3 className={`team-member-name ${hasName ? '' : 'is-placeholder'}`}>
                      {hasName ? member.name : `Team Member ${idx + 1}`}
                    </h3>

                    <div className="team-member-meta">
                      <div className="team-meta-row">
                        <span>PRN</span>
                        <strong className={`tabular ${hasPrn ? '' : 'is-placeholder'}`}>
                          {hasPrn ? member.prn : 'Not set'}
                        </strong>
                      </div>
                      {(hasRole || !hasName) && (
                        <div className="team-meta-row">
                          <span>Role</span>
                          <strong className={hasRole ? '' : 'is-placeholder'}>
                            {hasRole ? member.role : 'Optional'}
                          </strong>
                        </div>
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
