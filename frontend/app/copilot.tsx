'use client';

import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { api, BASE, post } from '../lib/api';
import type { ModelStatus, Run } from '../lib/api';
import { label, safeCitation } from '../lib/workstation';
import { Badge, Icon, Message, Panel } from './ui';

type Scope = { run_id: string | null; image_id: string | null; component_id: number | null };
type Source = { source: string; text: string; url?: string };
type Reply = { answer: string; route: string; mode: string; warnings: string[]; sources: Source[]; context?: Scope };
type Turn = { id: string; question: string; scope: Scope; reply?: Reply; error?: string };
type Chat = { id: string; title: string; turns: Turn[] };
const storageKey='cadinspect.copilot.v2';

const questions = [
    ['Missing components','Which components are missing?'],
    ['Agent actions','What actions did the agent perform?'],
    ['Largest deviation','What is the largest positional deviation?'],
    ['Calibration requirements','What equipment establishes calibrated physical scale in millimetres?'],
];

export default function Copilot({ runs, runId, imageId, componentId }: { runs: Run[]; runId: string; imageId: string; componentId: number | null }) {
    const [chats,setChats]=useState<Chat[]>([]);
    const [chatId,setChatId]=useState('');
    const [hydrated,setHydrated]=useState(false);
    const [scopeRun,setScopeRun]=useState(runId);
    const [scopeImage,setScopeImage]=useState(imageId);
    const [component,setComponent]=useState(componentId===null?'':String(componentId));
    const [compare,setCompare]=useState('');
    const [mode,setMode]=useState('offline');
    const [question,setQuestion]=useState('');
    const [pending,setPending]=useState('');
    const [status,setStatus]=useState<ModelStatus>();
    const [statusError,setStatusError]=useState(false);
    const [elapsed,setElapsed]=useState(0);
    const abort=useRef<AbortController | null>(null);
    const bottom=useRef<HTMLDivElement>(null);
    const composer=useRef<HTMLTextAreaElement>(null);
    const completed=runs.filter(run=>run.status==='completed');
    const selected=completed.find(run=>run.id===scopeRun);
    const photo=selected?.summary?.find(item=>item.image_id===scopeImage);
    const chat=chats.find(item=>item.id===chatId);

    useEffect(()=>{
        try {
            const data=JSON.parse(window.localStorage.getItem(storageKey) ?? '[]') as Chat[];
            if(Array.isArray(data)) {
                const valid=data.filter(item=>typeof item?.id==='string'&&typeof item?.title==='string'&&Array.isArray(item?.turns));
                setChats(valid); setChatId(valid[0]?.id ?? '');
            }
        } catch { /* Browser storage is optional. */ }
        setHydrated(true);
        const controller=new AbortController();
        api<ModelStatus>('/api/copilot/status',{signal:controller.signal}).then(setStatus).catch(()=>{
            if(!controller.signal.aborted)setStatusError(true);
        });
        return ()=>{controller.abort();abort.current?.abort();abort.current=null;};
    },[]);

    useEffect(()=>{
        if (!hydrated) return;
        try{
            const bounded=chats.slice(0,8).map(item=>({...item,turns:item.turns.filter(turn=>turn.reply||turn.error).slice(-14)}));
            while(bounded.length>1 && JSON.stringify(bounded).length>900000) bounded.pop();
            window.localStorage.setItem(storageKey,JSON.stringify(bounded));
        }catch { /* Live conversation remains available when storage is full. */ }
    },[chats,hydrated]);

    useEffect(()=>{
        if (!pending) return;
        const interval=window.setInterval(()=>setElapsed(seconds=>seconds+1),1000);
        return ()=>window.clearInterval(interval);
    },[pending]);
    useEffect(()=>{ if(chat?.turns.length) bottom.current?.scrollIntoView({block:'nearest'}); },[chat?.turns, pending]);

    function newChat(){
        setChatId('');
        setQuestion('');
        composer.current?.focus();
    }

    async function send(event?: FormEvent, suggestion?: string){
        event?.preventDefault();
        const prompt=(suggestion ?? question).trim();
        if(prompt.length<3 || abort.current) return;
        const id=chatId || crypto.randomUUID();
        const turnId=crypto.randomUUID();
        const scope:Scope={run_id:selected?.id ?? null,image_id:photo?.image_id ?? null,component_id:photo&&component?Number(component):null};
        const previous=chat?.turns.at(-1)?.reply?.context;
        const context=previous?.run_id===scope.run_id && previous?.image_id===scope.image_id ? previous : undefined;
        setChatId(id); setQuestion(''); setPending(turnId); setElapsed(0);
        setChats(list=>{
            const existing=list.find(item=>item.id===id);
            const next:Chat={id,title:existing?.title ?? prompt.slice(0,64),turns:[...(existing?.turns ?? []),{id:turnId,question:prompt,scope}]};
            return [next,...list.filter(item=>item.id!==id)].slice(0,8);
        });
        const controller=new AbortController();
        abort.current=controller;
        let result: Pick<Turn,'reply'|'error'>;
        try{
            result={reply:await post<Reply>('/api/copilot/ask',{question:prompt,...scope,mode,context,compare_run_id:compare||null},controller.signal)};
        }catch(error){
            result={error:controller.signal.aborted?'Request cancelled.':String(error)};
        }finally{
            if(abort.current===controller)abort.current=null;
            setPending('');
        }
        setChats(list=>list.map(item=>item.id===id?{...item,turns:item.turns.map(turn=>turn.id===turnId?{...turn,...result}:turn)}:item));
    }

    const modelReady=status?.local_model?.ready;
    return <div className="copilot-layout">
        <Panel title="Conversation" icon="chat" action={<button className="button compact" onClick={newChat}><Icon name="plus" size={15}/>New chat</button>}>
            <div className="conversation" aria-live="polite">
                {!chat?.turns.length && <div className="chat-empty">
                    <span className="chat-emblem"><Icon name="chat" size={24}/></span><h3>Ask about this inspection</h3>
                    <p className="muted">Get component decisions, agent activity and equipment requirements with cited evidence.</p>
                    <div className="suggestions">{questions.map(([title,prompt])=><button key={title} className="button secondary" disabled={!!pending} onClick={()=>void send(undefined,prompt)}>
                        {title}<Icon name="arrow" size={16}/></button>)}</div>
                </div>}
                {chat?.turns.map(turn=><article className="chat-turn" key={turn.id}>
                    <div className="chat-question"><span>You</span><p>{turn.question}</p>
                        {turn.scope.run_id && <small>Run {turn.scope.run_id.slice(0,8)}{turn.scope.image_id?` · image ${turn.scope.image_id}`:''}
                            {turn.scope.component_id?` · stencil ${turn.scope.component_id}`:''}</small>}</div>
                    {turn.reply && <div className="chat-answer"><div className="chat-message-head"><Icon name="chat" size={16}/><strong>Inspection Copilot</strong>
                        <Badge value={turn.reply.mode==='local_extract'?'Local extract':'Offline evidence'}/></div>
                        <p className="answer-text">{turn.reply.answer}</p>
                        {turn.reply.warnings.length > 0 && <details className="answer-notes"><summary>Response notes ({turn.reply.warnings.length})</summary>
                            <ul>{turn.reply.warnings.map((warning,index)=><li key={index}>{warning}</li>)}</ul></details>}
                        {turn.reply.warnings.some(warning=>warning.toLowerCase().includes('offline retrieval used')) && <div className="fallback-note">The local model fell back to offline retrieval.</div>}
                        {turn.reply.sources.length>0 && <div className="citations"><h3>Sources</h3>
                            {turn.reply.sources.map((source,index)=><details key={index}><summary><span className="citation-id">{index+1}</span><span>{source.source}</span></summary>
                                <pre>{source.text}</pre>{safeCitation(source.url) && <a className="button compact" href={BASE+source.url!} target="_blank" rel="noreferrer">Open evidence <Icon name="external" size={14}/></a>}</details>)}</div>}
                    </div>}
                    {turn.error && <div className="chat-answer"><Message error>{turn.error} <button className="text-button" onClick={()=>{setQuestion(turn.question);composer.current?.focus();}}>Try again</button></Message></div>}
                    {pending===turn.id && <div className="working" role="status"><span className="spinner"/>Retrieving evidence… <span className="mono">{elapsed}s</span></div>}
                </article>)}
                <div ref={bottom}/>
            </div>
            <form className="composer" onSubmit={event=>void send(event)}>
                <label className="sr-only" htmlFor="copilot-question">Question</label>
                <textarea ref={composer} id="copilot-question" placeholder="Ask about a component, measurement or recorded run…" rows={2} maxLength={1000}
                    value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>{
                        if (e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing) {e.preventDefault();void send();}
                    }} />
                <div><small>Enter to send · Shift+Enter for a new line</small>{pending ?
                    <button type="button" className="button" onClick={()=>abort.current?.abort()}>Cancel request</button> :
                    <button className="button primary" disabled={question.trim().length<3}><Icon name="send" size={16}/>Send</button>}</div>
            </form>
        </Panel>
        <aside className="copilot-sidebar">
            <Panel title="Inspection context" icon="scan">
                <div className="panel-body field-stack">
                    <label>Run<select value={scopeRun} onChange={e=>{setScopeRun(e.target.value);setScopeImage('');setComponent('');setCompare('');}}>
                        <option value="">Documentation only</option>{completed.map(run=><option value={run.id} key={run.id}>{label(run.profile)} · {run.id.slice(0,8)}</option>)}</select></label>
                    <label>Image<select disabled={!selected} value={photo?.image_id ?? ''} onChange={e=>{setScopeImage(e.target.value);setComponent('');}}>
                        <option value="">All images / choose image</option>{selected?.summary?.map(item=><option key={item.image_id} value={item.image_id}>{item.assembly_id} / {item.image}</option>)}</select></label>
                    <label>Stencil ID (optional)<input type="number" min="1" max="255" disabled={!photo} value={component}
                        onChange={e=>{const value=e.target.valueAsNumber;setComponent(!Number.isFinite(value)?'':String(Math.min(255,Math.max(1,Math.trunc(value)))));}} /></label>
                    <label>Comparison run<select value={compare} disabled={!selected} onChange={e=>setCompare(e.target.value)}><option value="">No comparison</option>
                        {completed.filter(run=>run.id!==scopeRun).map(run=><option key={run.id} value={run.id}>{label(run.profile)} · {run.id.slice(0,8)}</option>)}</select></label>
                    <label>Retrieval mode<select value={mode} onChange={e=>setMode(e.target.value)}><option value="offline">Offline evidence</option><option value="local">Local model</option></select></label>
                    <div className="model-status"><Badge value={modelReady?'Model ready':status?'Offline available':statusError?'Status unavailable':'Checking model'} />
                        {status?.local_model?.model && <small className="mono">{status.local_model.model}</small>}</div>
                    <p className="fine-print">Facts come from the selected inspection record. The local model selects documentation excerpts when available.</p>
                </div>
            </Panel>
            <Panel title="Saved conversations" icon="history" action={<span className="mono muted">{chats.length}</span>}>
                <div className="saved-chats">{chats.length ? chats.map(item=><button key={item.id} type="button" aria-pressed={item.id===chatId}
                    onClick={()=>setChatId(item.id)}><Icon name="chat" size={15}/><span>{item.title}</span><Icon name="chevron" size={14}/></button>) :
                    <p className="muted">Conversation history is saved in this browser.</p>}</div>
            </Panel>
        </aside>
    </div>;
}
