import { useState } from 'react';
import { Button, Card, Radio, Space, Tag, Typography } from 'antd';
import { Link } from 'react-router-dom';
import replay from '../fixtures/after-school-replay.json';
import { rankActivityHistory } from '../services/supportActivityHistory';
import type { ActivityAttempt, ActivityOutcome, RepeatPreference } from '../services/supportActivityHistory';
import './after-school-review.css';

type ReviewState = 'before_sync' | 'after_sync' | 'confirm_rest' | 'confirm_recovery';
const responses = {
  unavailable: { label: '现在没条件做', explanation: '这条反馈只用于估计活动能不能做。' },
  completed_unhelpful: { label: '做完没帮助', explanation: '已记录完成，以及这次没有帮助。' },
  completed_helpful: { label: '做完有帮助', explanation: '已记录完成，以及这次有帮助。' },
  completed_unrated: { label: '做完了，暂不评价', explanation: '已记录完成，帮助体验保持原样。' },
  skipped: { label: '先跳过', explanation: '本次跳过，活动估计保持原样。' },
};
const checkInOptions = {
  unwind: { label: '有点紧绷，想放松', reason: '你选了放松，先看看可以安静做一会儿的活动。' },
  express: { label: '心里有些事，想表达', reason: '你选了表达，先看看能写下来或画出来的活动。' },
  any: { label: '暂时说不清，看看选项', reason: '先按你现在的场地和可用时间看看。' },
};
type SupportGoal = keyof typeof checkInOptions;
type PastReport = 'not_shared' | 'calm';
type DemoProfile = 'new' | 'familiar';
const labels: Record<string, string> = {
  insufficient_evidence: '证据不足',
  context_changes_result: '活动情境会改变判断',
  sustained_elevation: '相较个人基线持续偏高',
  no_sustained_elevation: '未见持续偏高',
};
const percent = new Intl.NumberFormat('zh-CN', { style: 'percent', maximumFractionDigits: 0 });

export default function WearableReplay() {
  const [review, setReview] = useState<ReviewState>('before_sync');
  const [pastReport, setPastReport] = useState<PastReport>('not_shared');
  const [checkInDismissed, setCheckInDismissed] = useState(false);
  const [profile, setProfile] = useState<DemoProfile>('new');
  const [showSleepSample, setShowSleepSample] = useState(false);
  const [step, setStep] = useState<'review' | 'check-in' | 'activity' | 'done'>('review');
  const [goal, setGoal] = useState<SupportGoal | null>(null);
  const [place, setPlace] = useState<'home' | 'school'>('home');
  const [minutes, setMinutes] = useState<5 | 12>(12);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<ActivityOutcome | null>(null);
  const [repeat, setRepeat] = useState<RepeatPreference>('unset');
  const [history, setHistory] = useState<ActivityAttempt[]>([]);
  const [showInterest, setShowInterest] = useState(false);
  const episode = replay.episode_review.states[review];
  const decision = replay.episode_check_ins[`${review}:${profile}:${pastReport}`];
  const sleepMinutes = replay.sleep_demo.duration_minutes;
  const seed = replay.activity_rankings[goal ?? 'any'][`${place}:${minutes}:1`];
  const options = rankActivityHistory(seed, place, history);
  const attemptsHere = history.filter(attempt => attempt.place === place).length;
  const comparisons = episode.reconstructed.comparisons;
  const hasComparisons = comparisons.some(item => item.reference_bpm !== null);
  const selected = options.ranked.find(item => item.activity.activity_id === selectedId);
  const draft: ActivityAttempt | null = feedback && selectedId ? { activityId: selectedId, place, outcome: feedback, repeat } : null;
  const next = draft ? rankActivityHistory(seed, place, [...history, draft]) : undefined;
  const completed = feedback?.startsWith('completed_');
  const interestSuggestion = next?.interest;

  function changeReview(nextReview: ReviewState) {
    setReview(nextReview);
    if (nextReview === 'before_sync') {
      setPastReport('not_shared');
      setCheckInDismissed(false);
      setProfile('new');
      setShowSleepSample(false);
      setStep('review');
      setGoal(null);
      setHistory([]);
      resetActivity();
    }
  }

  function resetActivity() {
    setSelectedId(null);
    setFeedback(null);
    setRepeat('unset');
    setShowInterest(false);
  }

  function recordFeedback(value: ActivityOutcome) {
    setFeedback(value);
    if (!value.startsWith('completed_')) setRepeat('unset');
  }

  function recordAttempt() {
    if (!draft) return;
    if (draft.outcome !== 'skipped') setHistory(previous => [...previous, draft]);
    resetActivity();
  }

  return (
    <section aria-label="放学后回看" className="gh-sec gh-after-school">
      <header className="gh-after-school__intro">
        <Space wrap><Tag color="magenta">合成数据演示</Tag><Link to="/chat">直接去 AI 倾诉</Link></Space>
        <Typography.Title level={1}>放学后回看</Typography.Title>
        <Typography.Paragraph>回看当时的身体线索。之后可以按现在的需要选一种支持。</Typography.Paragraph>
      </header>
      <Card title="回看放学前的身体线索">
        <details>
          <summary>线索来源与设备权限</summary>
          <ul>
            <li>文字与本人自述：可直接选择，也可到倾诉页输入。</li>
            <li>语音与表情：在倾诉或通话中由本人开启手机麦克风和摄像头，可查看输入质量。</li>
            <li>心率与活动：本页使用带时间戳的合成记录，手表接入待验证。</li>
            <li>睡眠：{showSleepSample
              ? `上一晚 ${Math.floor(sleepMinutes / 60)} 小时 ${sleepMinutes % 60} 分钟（合成示例，仅供回看）`
              : '暂无记录，可以继续回看。'}</li>
          </ul>
          <Space wrap>
            <Button size="small" aria-pressed={showSleepSample} onClick={() => setShowSleepSample(current => !current)}>
              {showSleepSample ? '恢复为无睡眠记录' : '查看合成睡眠示例'}
            </Button>
            <Link to="/chat?panel=quality">打开倾诉与输入质量检查</Link>
            <Link to="/call">打开语音通话</Link>
          </Space>
        </details>
        <div className="gh-after-school__evidence" aria-live="polite">
          <div><Typography.Text type="secondary">当时能看到</Typography.Text><strong>{labels[episode.original.status]}</strong></div>
          <div><Typography.Text type="secondary">后来补齐的记录</Typography.Text><strong>{labels[episode.reconstructed.status]}</strong><small>同步补到 {episode.late_new_samples} 条心率记录</small></div>
          <div><Typography.Text type="secondary">本人确认后</Typography.Text><strong>{episode.confirmed ? labels[episode.confirmed.status] : '尚未确认'}</strong></div>
        </div>
        {hasComparisons && (
          <details className="gh-after-school__actions">
            <summary>为什么不同活动会得出不同判断？</summary>
            <ul>
              {comparisons.map(item => (
                <li key={item.activity}>
                  {item.activity === 'rest' ? '静坐时' : '运动恢复时'}的个人参考值为 {item.reference_bpm} 次/分
                  ，{labels[item.status]}。
                </li>
              ))}
            </ul>
            <Typography.Paragraph type="secondary">心率随活动变化。你的感受由你来描述。</Typography.Paragraph>
          </details>
        )}
        <Space wrap className="gh-after-school__actions">
          {review === 'before_sync' ? (
            <Button type="primary" onClick={() => changeReview('after_sync')}>查看同步后的记录</Button>
          ) : (
            <>
              <Button aria-pressed={review === 'confirm_rest'} onClick={() => changeReview('confirm_rest')}>当时在静坐</Button>
              <Button aria-pressed={review === 'confirm_recovery'} onClick={() => changeReview('confirm_recovery')}>当时刚运动完</Button>
              <Button type="link" onClick={() => changeReview('before_sync')}>重放片段</Button>
            </>
          )}
        </Space>
        <details className="gh-after-school__actions">
          <summary>补充当时的感受（选填）</summary>
          <fieldset className="gh-after-school__repeat">
            <legend>回想这段记录时，你记得当时的感受吗？</legend>
            <Radio.Group aria-label="当时的感受" value={pastReport} onChange={event => setPastReport(event.target.value)}>
              <Space wrap>
                <Radio value="not_shared">先不补充</Radio>
                <Radio value="calm">当时感觉挺平静</Radio>
              </Space>
            </Radio.Group>
          </fieldset>
          <div aria-live="polite">
            {decision.question && !checkInDismissed && (
              <div className="gh-after-school__pick">
                <p>按静坐基线看，这段心率持续偏高。你记得当时挺平静，可以再核对一下当时的活动。</p>
                <p><strong>{decision.question}</strong></p>
                <details>
                  <summary>比较两种问法（演示关系阶段）</summary>
                  <Radio.Group aria-label="演示关系阶段" value={profile} onChange={event => setProfile(event.target.value)}>
                    <Space wrap><Radio value="new">初次互动</Radio><Radio value="familiar">已熟悉</Radio></Space>
                  </Radio.Group>
                </details>
                <Button type="link" onClick={() => setCheckInDismissed(true)}>跳过这次核对</Button>
              </div>
            )}
            {checkInDismissed && <Typography.Text type="secondary">已跳过本片段核对，可以继续选择支持。</Typography.Text>}
          </div>
        </details>
        {step === 'review' && (
          <Space wrap className="gh-after-school__actions">
            <Button type={episode.confirmed ? 'primary' : 'default'} onClick={() => setStep('check-in')}>
              看看现在有哪些支持
            </Button>
            <Button onClick={() => setStep('done')}>这次先到这里</Button>
          </Space>
        )}
      </Card>

      {(step === 'check-in' || step === 'activity') && (
        <Card title="此刻你想得到什么支持？">
          <Space wrap aria-label="选择你想要的支持">
            {(Object.keys(checkInOptions) as SupportGoal[]).map(key => (
              <Button key={key} aria-pressed={goal === key} onClick={() => {
                setGoal(key);
                resetActivity();
                setStep('activity');
              }}>{checkInOptions[key].label}</Button>
            ))}
          </Space>
          <Space wrap className="gh-after-school__actions">
            <Link to="/chat">打开 AI 倾诉</Link>
            <Button type="link" onClick={() => setStep('done')}>这次先到这里</Button>
          </Space>
        </Card>
      )}

      {step === 'activity' && goal && (
        <Card title="选一个现在做得到的小尝试">
          <Typography.Paragraph type="secondary">{checkInOptions[goal].reason}</Typography.Paragraph>
          <Space wrap align="start">
            <Radio.Group aria-label="所在位置" value={place} onChange={event => { setPlace(event.target.value); resetActivity(); }}>
              <Radio.Button value="home">在家</Radio.Button>
              <Radio.Button value="school">在学校</Radio.Button>
            </Radio.Group>
            <Radio.Group aria-label="可用时间" value={minutes} onChange={event => { setMinutes(event.target.value); resetActivity(); }}>
              <Radio.Button value={5}>5 分钟</Radio.Button>
              <Radio.Button value={12}>12 分钟</Radio.Button>
            </Radio.Group>
          </Space>
          <div className="gh-after-school__actions" aria-live="polite">
            <Typography.Text type="secondary">本次回看在{place === 'home' ? '家' : '学校'}已记录 {attemptsHere} 条有效反馈</Typography.Text>
            {history.length > 0 && (
              <Button type="link" onClick={() => { setHistory([]); resetActivity(); }}>清除本次活动记录</Button>
            )}
          </div>
          {!selected ? (
            <>
              <div className="gh-after-school__choices">
                {options.ranked.map((item, index) => (
                  <div className="gh-after-school__pick" key={item.activity.activity_id}>
                    <Typography.Title level={4}>{item.activity.title}</Typography.Title>
                    <Typography.Text type="secondary">约 {item.activity.minimum_minutes} 分钟</Typography.Text>
                    <Button type={index === 0 ? 'primary' : 'default'} onClick={() => setSelectedId(item.activity.activity_id)}>
                      选择<span className="gh-after-school__sr-only">{item.activity.title}</span>
                    </Button>
                  </div>
                ))}
              </div>
              <Button type="link" onClick={() => setStep('done')}>这次先到这里</Button>
            </>
          ) : (
            <>
              <div className="gh-after-school__pick">
                <Typography.Title level={4}>{selected.activity.title}</Typography.Title>
                <Typography.Text type="secondary">约 {selected.activity.minimum_minutes} 分钟</Typography.Text>
                <Button type="link" onClick={resetActivity}>换个活动</Button>
              </div>
              <Space wrap aria-label="这次活动怎么样">
                {(Object.keys(responses) as ActivityOutcome[]).map(key => (
                  <Button key={key} aria-pressed={feedback === key} onClick={() => recordFeedback(key)}>{responses[key].label}</Button>
                ))}
              </Space>
              {feedback && <p role="status">{responses[feedback].explanation}</p>}
              {completed && (
                <fieldset className="gh-after-school__repeat">
                  <legend>下次还想做吗？</legend>
                  <Radio.Group aria-label="下次还想做吗" value={repeat} onChange={event => setRepeat(event.target.value)}>
                    <Space wrap><Radio value="yes">还想做</Radio><Radio value="no">想换一种</Radio><Radio value="unset">暂不回答</Radio></Space>
                  </Radio.Group>
                </fieldset>
              )}
              {next && (
                <div className="gh-after-school__pick" aria-live="polite">
                  <Typography.Title level={4}>下次建议预览</Typography.Title>
                  <p>同一场地和时长的常规建议：{next.ranked[0]?.activity.title ?? '暂无可选活动'}</p>
                  <p>本次选择的活动：{percent.format(next.ranked.find(item => item.activity.activity_id === selectedId)?.helpfulness_after_completion ?? selected.helpfulness_after_completion)} 的帮助体验估计</p>
                  {completed && (
                    <>
                      <Button aria-pressed={showInterest} onClick={() => setShowInterest(value => !value)}>
                        {showInterest ? '关闭兴趣建议' : '按继续意愿看看'}
                      </Button>
                      {showInterest && (
                        <p><strong>兴趣建议：{interestSuggestion?.activity.title ?? '暂无合适选项'}</strong>
                          {repeat === 'no' && ' · 这次的帮助反馈仍保留。'}
                        </p>
                      )}
                    </>
                  )}
                </div>
              )}
              <Space wrap>
                {draft && <Button type="primary" onClick={recordAttempt}>
                  {draft.outcome === 'skipped' ? '跳过，回到活动列表' : '记录反馈，查看下一轮'}
                </Button>}
                <Button type="link" onClick={() => setStep('done')}>结束回看</Button>
              </Space>
            </>
          )}
        </Card>
      )}
      {step === 'done' && <Card><Space wrap><Typography.Text>本次回看到这里。</Typography.Text><Link to="/">返回首页</Link></Space></Card>}
    </section>
  );
}

