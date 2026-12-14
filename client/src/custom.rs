//! Manage private rooms over HTTP and downloaded stages through the local agent.

use std::{
    io::{self, IsTerminal, Write},
    thread,
    time::{Duration, Instant},
};

use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};

use crate::{
    chat::{terminal, Account, HttpError, NOT_LOGGED_IN},
    sock::{self, RequestError, Socket},
    status::{gib, CacheEntry},
};

const QWEN: &str = "qwen4-35b-a3b";
const QWEN_QUANT: &str = "Q4_K";
const LEAVE_FIRST: &str = "already in a custom room; run publicompute custom leave first";
const CLEAN_REMINDER: &str = "Run publicompute custom clean to review downloaded files.";
const ROTATE_REMINDER: &str = "Run publicompute custom rotate-code to get a new invite code.";

#[derive(Deserialize)]
pub(crate) struct Model {
    pub id: String,
    kind: String,
    display_name: String,
    pub(crate) architecture: String,
    repo: Option<String>,
    quantization: String,
    license: String,
    total_bytes: u64,
}

impl Model {
    fn label(&self, account: &Account) -> String {
        if self.display_name.is_empty() || self.display_name == self.id {
            account.text(&self.id)
        } else {
            format!(
                "{} ({})",
                account.text(&self.display_name),
                account.text(&self.id)
            )
        }
    }

    fn repo(&self, account: &Account) -> String {
        self.repo
            .as_deref()
            .filter(|s| !s.is_empty())
            .map_or_else(|| "-".into(), |repo| account.text(repo))
    }
}

#[derive(Deserialize)]
struct Member {
    owner_id: String,
    role: String,
    #[serde(default)]
    you: bool,
}

#[derive(Deserialize)]
pub(crate) struct Room {
    pub id: String,
    pub model: Model,
    role: String,
    ctx_per_slot: u32,
    members: Vec<Member>,
    code: Option<String>,
}

impl Room {
    fn label(&self, account: &Account) -> String {
        format!(
            "room {} ({})",
            account.text(&self.id),
            self.model.label(account)
        )
    }

    fn creator(&self) -> bool {
        self.role == "creator"
    }
}

#[derive(Deserialize)]
struct Preview {
    room_id: Option<String>,
    model: Model,
    estimated_stage_bytes: Vec<u64>,
    ctx_per_slot: u32,
    member_count: usize,
    responsibility: String,
}

#[derive(Deserialize)]
struct Invite {
    code: String,
}

#[derive(Deserialize)]
struct Acknowledged {
    ok: bool,
}

pub(crate) fn room(account: &Account) -> Result<Option<Room>, HttpError> {
    #[derive(Deserialize)]
    struct Status {
        #[serde(deserialize_with = "Deserialize::deserialize")]
        room: Option<Room>,
    }

    account
        .request::<Status>("/v1/custom", None)
        .map(|status| status.room)
}

pub(crate) fn error_text(error: &HttpError) -> String {
    let HttpError::Response {
        status,
        code,
        message,
    } = error
    else {
        return error.message();
    };
    match (*status, code.as_str()) {
        (409, "owner_required") => {
            "link your card to your account on publicompute.com, then try again".into()
        }
        (409, "already_in_room") => LEAVE_FIRST.into(),
        (409, "room_changed") => {
            "your custom room changed; run publicompute custom to check the current room".into()
        }
        (404, "unknown_url" | "") => "this server does not support custom rooms".into(),
        (422, "missing_ple_shard") if message.is_empty() => "Add --head-shard <url>.".into(),
        (422, "missing_ple_shard") => format!("{message} Add --head-shard <url>."),
        (422, "unsupported_architecture") if !message.is_empty() => message.clone(),
        _ => error.message(),
    }
}

fn current_room(account: &Account) -> Result<Room, String> {
    room(account)
        .map_err(|error| error_text(&error))?
        .ok_or_else(|| "not in a custom room".into())
}

fn check_outside_room(account: &Account) -> Result<(), String> {
    if room(account).map_err(|error| error_text(&error))?.is_some() {
        return Err(LEAVE_FIRST.into());
    }
    Ok(())
}

fn mutate<T: DeserializeOwned>(
    account: &Account,
    path: &str,
    body: Value,
    issues_code: bool,
    kicked_owner: Option<&str>,
) -> Result<T, String> {
    match account.request(path, Some(body)) {
        Ok(result) => Ok(result),
        Err(HttpError::Uncertain) => {
            let state = match room(account) {
                Ok(Some(room)) => {
                    if let Some(target) = kicked_owner {
                        let name = account.text(target);
                        if room.members.iter().any(|member| member.owner_id == target) {
                            format!("Member {name} is still in the room. Run publicompute custom kick again.")
                        } else {
                            format!("Member {name} was removed from the room. {ROTATE_REMINDER}")
                        }
                    } else {
                        let reminder = if issues_code && room.creator() { ROTATE_REMINDER } else { "" };
                        format!("Your account is currently in {}. {reminder}", room.label(account)).trim_end().to_owned()
                    }
                }
                Ok(None) => "Your account is currently outside a custom room.".into(),
                Err(error) => format!("Could not refresh room status. {}. Run publicompute custom to check membership.", error_text(&error)),
            };
            Err(format!("the API response was lost or incomplete. {state}"))
        }
        Err(error) => Err(error_text(&error)),
    }
}

fn remove_from_room(account: &Account, path: &str, room: &Room) -> Result<(), String> {
    let reply: Acknowledged = mutate(account, path, json!({"expected_room_id": room.id}), false, None)?;
    if !reply.ok {
        return Err("the API did not acknowledge the room change".into());
    }
    Ok(())
}

struct Options<'a> {
    api: Option<&'a str>,
    yes: bool,
    args: Vec<&'a str>,
}

impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut options = Self {
            api: None,
            yes: false,
            args: Vec::new(),
        };
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            match arg {
                "--api" if options.api.is_none() => {
                    options.api = Some(args.next().ok_or("--api needs a URL")?)
                }
                "--yes" if !options.yes => options.yes = true,
                "--api" | "--yes" => return Err("options must appear once".into()),
                _ => options.args.push(arg),
            }
        }
        Ok(options)
    }
}

pub(crate) fn run(socket: &Socket, args: &[String]) -> Result<String, String> {
    let options = Options::parse(args)?;
    let args = options.args.as_slice();
    if let ["clean", rest @ ..] = args {
        if options.api.is_some() {
            return Err("custom clean uses the local agent socket".into());
        }
        return clean(socket, rest, options.yes);
    }
    if matches!(args, ["--help"] | ["-h"]) {
        return Ok(concat!(
            "usage: publicompute custom [--api URL]\n",
            "       publicompute custom create <qwen4|URL> [--ctx 32k|64k|100k] [--head-shard URL]\n",
            "       publicompute custom join [CODE|--code-stdin] [--yes]\n",
            "       publicompute custom leave|delete [--yes]\n",
            "       publicompute custom kick <member> [--yes]\n",
            "       publicompute custom rotate-code\n",
            "       publicompute custom clean [list|keep [fp]|delete [fp]] [--yes]",
        ).into());
    }
    let account = Account::open(options.api)?;
    match args {
        [] if !options.yes => room_status(socket, &account),
        ["create", source, flags @ ..] if !options.yes => create(socket, &account, source, flags),
        ["join", code @ ..] => join(socket, &account, code, options.yes),
        ["leave"] | ["delete"] => leave_or_delete(&account, args[0], options.yes),
        ["kick", member] => kick(&account, member, options.yes),
        ["rotate-code"] if !options.yes => {
            let invite: Invite = mutate(&account, "/v1/custom/rotate-code", json!({}), true, None)?;
            invitation(&account, &invite.code)
        }
        _ => Err("invalid custom command; see publicompute custom --help".into()),
    }
}

fn room_status(socket: &Socket, account: &Account) -> Result<String, String> {
    let Some(room) = room(account).map_err(|error| error_text(&error))? else {
        return Ok("not in a custom room\nUse publicompute custom create <qwen4|URL> or publicompute custom join.".into());
    };
    let chain = sock::get_status(socket)
        .ok()
        .and_then(|status| status.contribution)
        .filter(|contribution| {
            contribution.room_id.as_deref() == Some(&room.id)
                && !contribution.detail.trim().is_empty()
        })
        .map_or_else(
            || match account.models() {
                Ok(models) => models
                    .iter()
                    .find(|model| model.room_id.as_deref() == Some(&room.id))
                    .and_then(|model| model.availability.open.as_deref())
                    .map_or_else(
                        || "room model unavailable in the catalog".into(),
                        |open| account.text(open),
                    ),
                Err(error) => error,
            },
            |contribution| account.text(&contribution.detail),
        );
    let mut lines = vec![
        format!("Custom {}", room.label(account)),
        format!("Repository: {}", room.model.repo(account)),
        format!("Type: {}", account.text(&room.model.kind)),
        format!("Quantization: {}", account.text(&room.model.quantization)),
        format!("License: {}", account.text(&room.model.license)),
        format!("Context per slot: {} tokens", room.ctx_per_slot),
        format!("Role: {}", account.text(&room.role)),
        format!("Chain: {chain}"),
        "Members:".into(),
    ];
    lines.extend(room.members.iter().map(|member| {
        format!(
            "  {} ({}){}",
            account.text(&member.owner_id),
            account.text(&member.role),
            if member.you { " (you)" } else { "" }
        )
    }));
    if room.creator() {
        lines.push(ROTATE_REMINDER.into());
    }
    Ok(lines.join("\n"))
}

pub(crate) fn normalize_model(id: &str) -> &str {
    if id == "qwen4" {
        QWEN
    } else {
        id
    }
}

fn prepare_qwen(socket: &Socket, account: &Account, quant: &str) -> Result<(), String> {
    let status = sock::get_status(socket).map_err(|error| account.text(&error))?;
    if status.weights_model.as_deref() == Some(QWEN)
        && status.weights_quant.as_deref() == Some(quant)
    {
        return Ok(());
    }
    eprintln!("The room will wait for the local Qwen4 weights. An API rejection can leave the model change running.");
    let reply = sock::set_preference(socket, Some(QWEN), Some(quant), None)
        .map_err(|error| account.text(&error))?;
    eprintln!("{}", account.text(&preference_text(&reply, Some(QWEN))?));
    Ok(())
}

fn create(
    socket: &Socket,
    account: &Account,
    source: &str,
    flags: &[&str],
) -> Result<String, String> {
    let mut context = None;
    let mut head_shard = None;
    let mut flags = flags.iter().copied();
    while let Some(flag) = flags.next() {
        match flag {
            "--ctx" if context.is_none() => {
                context = Some(match flags.next() {
                    Some("32k") => 32768,
                    Some("64k") => 65536,
                    Some("100k") => 102400,
                    _ => return Err("--ctx must be 32k, 64k, or 100k".into()),
                })
            }
            "--head-shard" if head_shard.is_none() => {
                head_shard = Some(flags.next().ok_or("--head-shard needs a URL")?)
            }
            _ => return Err("invalid create option; see publicompute custom --help".into()),
        }
    }
    let standard = normalize_model(source) == QWEN;
    if standard && (context.is_some() || head_shard.is_some()) {
        return Err(
            "Qwen4 uses the standard context and weights. Omit --ctx and --head-shard.".into(),
        );
    }
    check_outside_room(account)?;
    let body = if standard {
        prepare_qwen(socket, account, QWEN_QUANT)?;
        json!({"standard_model_id": QWEN})
    } else {
        let mut body = json!({"url": source});
        if let Some(context) = context {
            body["ctx_per_slot"] = json!(context);
        }
        if let Some(shard) = head_shard {
            body["head_shard_url"] = json!(shard);
        }
        body
    };
    let room: Room = mutate(account, "/v1/custom/rooms", body, true, None)?;
    Ok(format!(
        "Created {}\nArchitecture: {}\nLicense: {}\nSize: {}\n{}",
        room.label(account),
        account.text(&room.model.architecture),
        account.text(&room.model.license),
        size(room.model.total_bytes),
        invitation(account, room.code.as_deref().unwrap_or_default())?
    ))
}

fn invitation(account: &Account, code: &str) -> Result<String, String> {
    if !code.starts_with("PC-")
        || code.len() != 12
        || code.as_bytes()[7] != b'-'
        || !code
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 2 || i == 7 || b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return Err(format!(
            "the API did not return a valid invite code. {ROTATE_REMINDER}"
        ));
    }
    Ok(format!(
        "Invite code (shown only once): {}",
        account.text(code)
    ))
}

fn size(bytes: u64) -> String {
    format!("{:.1} GiB ({bytes} bytes)", gib(bytes))
}

fn join(socket: &Socket, account: &Account, args: &[&str], yes: bool) -> Result<String, String> {
    check_outside_room(account)?;
    let code = match args {
        [] | ["--code-stdin"] if io::stdin().is_terminal() => terminal::secret("Invite code: ")?,
        [] => return Err("pass the invite code with --code-stdin or as an argument".into()),
        ["--code-stdin"] => {
            let mut line = String::new();
            io::stdin()
                .read_line(&mut line)
                .map_err(|_| "cannot read the invite code from stdin")?;
            line
        }
        [code] if !code.starts_with("--") => {
            eprintln!("A code passed as an argument may appear in shell history. Use the prompt or --code-stdin to keep it private.");
            (*code).into()
        }
        _ => return Err("join takes one invite code or --code-stdin".into()),
    };
    let code = code.trim();
    if code.is_empty() {
        return Err("an invite code is required".into());
    }
    let body = json!({"code": code});
    let preview: Preview = account
        .request("/v1/custom/join/preview", Some(body.clone()))
        .map_err(|error| error_text(&error).replace(code, "[redacted]"))?;
    let label = preview.model.label(account);
    let room = preview.room_id.as_deref().map_or_else(
        || format!("room for {label}"),
        |id| format!("room {} ({label})", account.text(id)),
    );
    println!(
        "Join {room}\nRepository: {}\nLicense: {}\nContext per slot: {} tokens\nMembers: {}\n{}",
        preview.model.repo(account),
        account.text(&preview.model.license),
        preview.ctx_per_slot,
        preview.member_count,
        account.text(&preview.responsibility)
    );
    let standard = preview.model.id == QWEN && preview.model.kind == "standard";
    if standard {
        println!("Full local download: {}", size(preview.model.total_bytes));
    } else {
        let stages: Vec<_> = preview
            .estimated_stage_bytes
            .iter()
            .map(|&bytes| size(bytes))
            .collect();
        println!(
            "Estimated stage sizes for one possible split of the Hugging Face model: {}",
            stages.join(", ")
        );
    }
    confirm_account(account, &format!("Join {room}"), yes)?;
    if standard {
        prepare_qwen(socket, account, &preview.model.quantization)?;
    }
    let joined: Room = mutate(account, "/v1/custom/join", body, false, None)
        .map_err(|error| error.replace(code, "[redacted]"))?;
    Ok(format!("Joined {}", joined.label(account)))
}

fn leave_or_delete(account: &Account, action: &str, yes: bool) -> Result<String, String> {
    let room = current_room(account)?;
    let label = room.label(account);
    let deletes = action == "delete" || room.creator();
    if action == "delete" && !room.creator() {
        return Err("only the room creator can delete the room".into());
    }
    let description = if deletes {
        format!("Permanently delete {label} for all members")
    } else {
        format!("Leave {label}")
    };
    confirm_account(account, &description, yes)?;
    let path = if action == "delete" {
        "/v1/custom/delete"
    } else {
        "/v1/custom/leave"
    };
    remove_from_room(account, path, &room)?;
    let verb = if deletes { "Deleted" } else { "Left" };
    Ok(format!("{verb} {label}. {CLEAN_REMINDER}"))
}

fn kick(account: &Account, name: &str, yes: bool) -> Result<String, String> {
    let room = current_room(account)?;
    if !room.creator() {
        return Err("only the room creator can remove a member".into());
    }
    let member = if let Some(member) = room.members.iter().find(|member| member.owner_id == name) {
        member
    } else {
        let mut matches = room
            .members
            .iter()
            .filter(|member| !name.is_empty() && member.owner_id.starts_with(name));
        let member = matches.next().ok_or("room member not found")?;
        if matches.next().is_some() {
            return Err("member prefix is ambiguous; use the full member ID".into());
        }
        member
    };
    if member.role == "creator" {
        return Err("the room creator cannot be kicked".into());
    }
    let target = account.text(&member.owner_id);
    confirm_account(
        account,
        &format!(
            "Remove {target} from {} and replace its invite code",
            room.label(account)
        ),
        yes,
    )?;
    let invite: Invite = mutate(
        account,
        "/v1/custom/kick",
        json!({"owner_id": member.owner_id}),
        true,
        Some(&member.owner_id),
    )?;
    Ok(format!(
        "Removed {target}\n{}",
        invitation(account, &invite.code)?
    ))
}

fn confirm_account(account: &Account, action: &str, yes: bool) -> Result<(), String> {
    if yes {
        eprintln!("{action}.");
        return Ok(());
    }
    require_terminal()?;
    confirm(&format!("{action} as account {}", account.email()?))
}

fn require_terminal() -> Result<(), String> {
    if io::stdin().is_terminal() {
        Ok(())
    } else {
        Err("confirmation requires a terminal, pass --yes to confirm".into())
    }
}

fn confirm(action: &str) -> Result<(), String> {
    if matches!(choice(&format!("{action}? [y/N] "))?.as_str(), "y" | "yes") {
        Ok(())
    } else {
        Err("cancelled".into())
    }
}

fn choice(prompt: &str) -> Result<String, String> {
    require_terminal()?;
    eprint!("{prompt}");
    io::stderr()
        .flush()
        .map_err(|_| "cannot write confirmation prompt")?;
    let mut answer = String::new();
    io::stdin()
        .read_line(&mut answer)
        .map_err(|_| "cannot read confirmation")?;
    Ok(answer.trim().to_ascii_lowercase())
}

pub(crate) fn preference(
    socket: &Socket,
    use_model: bool,
    args: &[String],
) -> Result<String, String> {
    let options = Options::parse(args)?;
    let mut args = options.args.iter().copied();
    let mut quant = None;
    let mut sha = None;
    let model = if use_model {
        let model = args
            .next()
            .filter(|arg| !arg.starts_with("--"))
            .ok_or("use needs a model ID")?;
        while let Some(arg) = args.next() {
            match arg {
                "--quant" if quant.is_none() => {
                    quant = Some(args.next().ok_or("--quant needs a value")?)
                }
                "--weights-sha256" if sha.is_none() => {
                    sha = Some(args.next().ok_or("--weights-sha256 needs a value")?)
                }
                _ => return Err("invalid use option".into()),
            }
        }
        Some(normalize_model(model))
    } else {
        if args.next().is_some() {
            return Err("free accepts --yes and --api <URL>".into());
        }
        None
    };
    let status = sock::get_status(socket)?;
    let local_room = status.contribution.as_ref().and_then(|c| c.room_id.as_deref());
    let account = Account::optional(options.api)?;
    let current = match &account {
        Some(account) => match room(account) {
            Ok(room) => room,
            Err(error) if error.unauthorized() && local_room.is_some() => {
                return Err(NOT_LOGGED_IN.into())
            }
            Err(error)
                if error.unauthorized()
                    || error.is(409, "owner_required")
                    || error.unsupported_custom() =>
            {
                None
            }
            Err(error) => return Err(error_text(&error)),
        },
        None if local_room.is_some() => return Err(NOT_LOGGED_IN.into()),
        None => None,
    };
    if local_room != current.as_ref().map(|room| room.id.as_str()) {
        return Err("the agent and account report different custom room membership. Check the linked account and run publicompute custom".into());
    }
    if let Some((account, room)) = account.as_ref().zip(current.as_ref()) {
        if let Some(message) = status.update_message() {
            return Err(message);
        }
        if let Some(model_id) = model {
            // Check local refusals before confirming or leaving so a doomed switch keeps the room.
            preflight_model_change(socket, account, &status, model_id, quant, sha)?;
        }
        let change = match model {
            Some(model) => format!("Set the agent to use {}", account.text(model)),
            None => "Set the agent to free card mode".into(),
        };
        let departure = if room.creator() {
            "permanently delete"
        } else {
            "leave"
        };
        let consequences = if room.creator() {
            " for all members"
        } else {
            ""
        };
        confirm_account(
            account,
            &format!(
                "{change} and {departure} {}{consequences}",
                room.label(account)
            ),
            options.yes,
        )?;
        // Leave the room first so the coordinator releases any active custom stage and its disk reservation.
        remove_from_room(account, "/v1/custom/leave", room)?;
        if model.is_some() {
            // Check again after leaving because a custom download may have started during confirmation.
            wait_custom_download_clear(socket);
        }
        let verb = if room.creator() { "Deleted" } else { "Left" };
        let label = room.label(account);
        let accepted = match sock::set_preference(socket, model, quant, sha)
            .and_then(|reply| preference_text(&reply, model))
        {
            Ok(text) => account.text(&text),
            Err(error) => {
                let retry = account.text(&retry_preference_command(model, quant, sha));
                return Err(format!(
                    "{verb} {label}, but could not update the agent preference: {}. Run {retry} to retry.",
                    account.text(&error),
                ));
            }
        };
        return Ok(format!("{accepted}\n{verb} {label}. {CLEAN_REMINDER}"));
    }
    let reply = sock::set_preference(socket, model, quant, sha)?;
    Ok(match model {
        Some(model) => {
            terminal::single_line(&crate::use_reply_text(&reply, model)).into_owned()
        }
        None => "Free card: set".into(),
    })
}

fn preflight_model_change(
    socket: &Socket,
    account: &Account,
    status: &crate::status::Status,
    model: &str,
    quant: Option<&str>,
    sha: Option<&str>,
) -> Result<(), String> {
    let models = sock::get_models(socket)?;
    let available = models.iter().any(|entry| {
        entry.id == model
            && quant.is_none_or(|q| entry.quant == q)
            && sha.is_none_or(|h| {
                entry
                    .weights_sha256
                    .as_deref()
                    .is_some_and(|a| h.eq_ignore_ascii_case(a))
            })
    });
    if !available {
        return Err(format!(
            "model {} is not available on this agent",
            account.text(model)
        ));
    }
    let active_sha = status.weights_sha256.as_deref().or_else(|| {
        let active_id = status.weights_model.as_deref()?;
        models
            .iter()
            .find(|entry| {
                entry.id == active_id
                    && status
                        .weights_quant
                        .as_deref()
                        .is_none_or(|q| entry.quant == q)
            })
            .and_then(|entry| entry.weights_sha256.as_deref())
    });
    let target_sha = sha.or_else(|| {
        models
            .iter()
            .find(|entry| {
                entry.id == model
                    && quant.is_none_or(|q| entry.quant == q)
                    && entry.state.as_deref() == Some("available")
            })
            .and_then(|entry| entry.weights_sha256.as_deref())
    });
    let switching = status.weights_model.as_deref() != Some(model)
        || quant.is_some_and(|q| status.weights_quant.as_deref() != Some(q))
        || target_sha.is_some_and(|h| !active_sha.is_some_and(|a| h.eq_ignore_ascii_case(a)));
    if switching && status.paused {
        return Err("resume the agent before changing models".into());
    }
    Ok(())
}

fn wait_custom_download_clear(socket: &Socket) {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match sock::get_status(socket) {
            Ok(next) if next.custom_download.is_none() => return,
            Err(_) => return,
            Ok(_) => {}
        }
        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
            return;
        };
        if left.is_zero() {
            return;
        }
        thread::sleep(left.min(Duration::from_millis(50)));
    }
}

fn retry_preference_command(
    model: Option<&str>,
    quant: Option<&str>,
    sha: Option<&str>,
) -> String {
    let Some(model) = model else {
        return "publicompute free".into();
    };
    let mut command = format!("publicompute use {model}");
    if let Some(quant) = quant {
        command.push_str(&format!(" --quant {quant}"));
    }
    if let Some(sha) = sha {
        command.push_str(&format!(" --weights-sha256 {sha}"));
    }
    command
}

fn preference_text(reply: &Value, model: Option<&str>) -> Result<String, String> {
    match (reply["revision"].as_u64(), reply["state"].as_str(), model) {
        (Some(revision), _, Some(model)) => {
            Ok(format!("Using {model} (preference revision {revision})"))
        }
        (Some(revision), _, None) => Ok(format!("Free card: set (preference revision {revision})")),
        (_, Some(state @ ("switching" | "downloading")), Some(model)) => {
            let text = reply["text"]
                .as_str()
                .map_or_else(|| format!("{state} {model}"), str::to_owned);
            Ok(format!("Model change started: {text}"))
        }
        _ => Err("the agent did not acknowledge the requested preference".into()),
    }
}

fn inventory(socket: &Socket) -> Result<Vec<CacheEntry>, String> {
    let reply = sock::request_within(
        socket,
        &json!({"op": "custom_clean", "action": "list"}),
        sock::REQUEST_TIMEOUT,
    )
    .map_err(|error| error.to_string())?;
    serde_json::from_value(reply["entries"].clone())
        .map_err(|_| "invalid inventory from the agent".into())
}

fn cache_line(entry: &CacheEntry, full: bool) -> String {
    let fp = if full {
        &entry.model_fp
    } else {
        entry.model_fp.get(..16).unwrap_or(&entry.model_fp)
    };
    let name = if entry.repo.is_empty() {
        &entry.model_id
    } else {
        &entry.repo
    };
    let state = if entry.active {
        "in use"
    } else if entry.recorded && entry.status == "kept" {
        "kept"
    } else {
        "pending"
    };
    format!(
        "{}  {}  layers {}–{}  {:.1} GiB  {state}  room {}",
        terminal::single_line(fp),
        terminal::single_line(name),
        entry.layer_start,
        entry.layer_end,
        gib(entry.bytes),
        terminal::single_line(&entry.room_id)
    )
}

fn warn_redownload(entry: &CacheEntry, room_id: Option<&str>) {
    if room_id == Some(entry.room_id.as_str()) {
        eprintln!(
            "Files for current room {} will be downloaded again if the room needs this stage.",
            terminal::single_line(&entry.room_id)
        );
    }
}

fn clean(socket: &Socket, args: &[&str], yes: bool) -> Result<String, String> {
    let local_account = format!("local account UID {}", rustix::process::geteuid().as_raw());
    match args {
        ["list"] => list_cache(socket),
        [] if !io::stdin().is_terminal() => list_cache(socket),
        [] => {
            let status = sock::get_status(socket)?;
            let current = status
                .contribution
                .as_ref()
                .and_then(|c| c.room_id.as_deref());
            for entry in &status.pending_custom_cleanup {
                validate_fingerprint(&entry.model_fp, true)?;
                println!("{}", cache_line(entry, true));
                warn_redownload(entry, current);
                let action = choice(&format!(
                    "Files for room {} on {local_account}: [d]elete / [k]eep / [s]kip ",
                    terminal::single_line(&entry.room_id)
                ))?;
                match action.as_str() {
                    "d" | "delete" => {
                        println!("{}", clean_entry(socket, "delete", Some(&entry.model_fp))?)
                    }
                    "k" | "keep" => {
                        println!("{}", clean_entry(socket, "keep", Some(&entry.model_fp))?)
                    }
                    _ => {}
                }
            }
            if status.pending_custom_cleanup.is_empty() {
                return Ok("no custom files awaiting cleanup".into());
            }
            Ok(String::new())
        }
        ["keep", rest @ ..] if rest.len() <= 1 => {
            let fp = rest.first().copied();
            if let Some(fp) = fp {
                validate_fingerprint(fp, false)?;
            }
            clean_entry(socket, "keep", fp)
        }
        ["delete", rest @ ..] if rest.len() <= 1 => {
            let fp = rest.first().copied();
            if let Some(fp) = fp {
                validate_fingerprint(fp, false)?;
            }
            let entries = inventory(socket)?;
            let targets: Vec<_> = match fp {
                Some(fp) => {
                    let prefix = fp.to_ascii_lowercase();
                    let mut matches = entries
                        .iter()
                        .filter(|entry| entry.model_fp.starts_with(&prefix));
                    let target = matches
                        .next()
                        .ok_or("not_found: custom model cache entry not found")?;
                    if matches.next().is_some() {
                        return Err(
                            "bad_request: custom model fingerprint prefix is ambiguous".into()
                        );
                    }
                    vec![target]
                }
                None => entries
                    .iter()
                    .filter(|entry| entry.recorded && !entry.active)
                    .collect(),
            };
            if targets.is_empty() {
                return Ok("no custom files available to delete".into());
            }
            let status = sock::get_status(socket)?;
            let current = status
                .contribution
                .and_then(|contribution| contribution.room_id);
            let mut total = 0u64;
            for entry in &targets {
                validate_fingerprint(&entry.model_fp, true)?;
                total = total.saturating_add(entry.bytes);
                println!("{}", cache_line(entry, true));
                warn_redownload(entry, current.as_deref());
            }
            let action = format!(
                "Delete the listed room files ({:.1} GiB total) on {local_account}",
                gib(total)
            );
            if yes {
                eprintln!("{action}.");
            } else {
                confirm(&action)?;
            }
            let mut errors = Vec::new();
            for entry in targets {
                match delete_entry(socket, &entry.model_fp) {
                    Ok(message) => println!("{message}"),
                    Err(error @ RequestError::Refused { .. }) => {
                        errors.push(format!("{}: {error}", entry.model_fp));
                    }
                    Err(error) => {
                        errors.push(uncertain_delete(&entry.model_fp, &error));
                        return Err(errors.join("\n"));
                    }
                }
            }
            if errors.is_empty() {
                Ok(String::new())
            } else {
                Err(errors.join("\n"))
            }
        }
        _ => Err("usage: publicompute custom clean [list|keep [fp]|delete [fp]] [--yes]".into()),
    }
}

fn list_cache(socket: &Socket) -> Result<String, String> {
    let entries = inventory(socket)?;
    if entries.is_empty() {
        return Ok("no downloaded custom files".into());
    }
    Ok(entries
        .iter()
        .map(|entry| cache_line(entry, false))
        .collect::<Vec<_>>()
        .join("\n"))
}

fn validate_fingerprint(fp: &str, full: bool) -> Result<(), String> {
    if (fp.len() == 64 || (!full && fp.len() == 16)) && fp.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err("bad_request: expected a 64-digit fingerprint or a 16-digit hex prefix".into())
    }
}

fn clean_entry(socket: &Socket, action: &str, fp: Option<&str>) -> Result<String, String> {
    if action == "delete" {
        let fp = fp.ok_or("a full fingerprint is required to delete custom files")?;
        return delete_entry(socket, fp).map_err(|error| match error {
            RequestError::Refused { .. } => error.to_string(),
            _ => uncertain_delete(fp, &error),
        });
    }
    let reply = sock::request_within(
        socket,
        &json!({"op": "custom_clean", "action": "keep", "model_fp": fp}),
        sock::REQUEST_TIMEOUT,
    )
    .map_err(|error| error.to_string())?;
    Ok(format!(
        "Kept {} cache entries.",
        reply["kept"].as_array().map_or(0, Vec::len)
    ))
}

fn delete_entry(socket: &Socket, fp: &str) -> Result<String, RequestError> {
    let reply = sock::request_within(
        socket,
        &json!({"op": "custom_clean", "action": "delete", "model_fp": fp}),
        Duration::from_secs(60),
    )?;
    let mut message = format!(
        "{}: freed {}.",
        fp,
        size(reply["freed_bytes"].as_u64().unwrap_or_default())
    );
    if let Some(skipped) = reply["skipped_active"]
        .as_array()
        .filter(|skipped| !skipped.is_empty())
    {
        let fingerprints: Vec<_> = skipped
            .iter()
            .filter_map(Value::as_str)
            .map(terminal::single_line)
            .collect();
        message.push_str(&format!(" Skipped active: {}.", fingerprints.join(", ")));
    }
    Ok(message)
}

fn uncertain_delete(fp: &str, error: &RequestError) -> String {
    format!("deletion outcome for {fp} is uncertain ({error}). Run publicompute custom clean list to check.")
}
