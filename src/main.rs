use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

// A type node: None name = unbound type variable, Some name = concrete type.
// Shared + mutable via Rc<RefCell<>> because unification mutates type variables in place
// and multiple nodes can hold references to the same type variable.
#[derive(Debug, Clone)]
struct TypeNodeData {
    name: Option<String>,
    argument_types: Vec<TypeNode>,
    result_type: Option<TypeNode>,
}

type TypeNode = Rc<RefCell<TypeNodeData>>;

fn type_var() -> TypeNode {
    Rc::new(RefCell::new(TypeNodeData {
        name: None,
        argument_types: vec![],
        result_type: None,
    }))
}

fn type_node(name: &str, args: Vec<TypeNode>, result: Option<TypeNode>) -> TypeNode {
    Rc::new(RefCell::new(TypeNodeData {
        name: Some(name.to_string()),
        argument_types: args,
        result_type: result,
    }))
}

fn occurs_in_type(a: &TypeNode, b: &TypeNode) -> bool {
    if Rc::ptr_eq(a, b) {
        return true;
    }
    let b = b.borrow();
    b.name.is_some() && occurs_in(a, &b.argument_types)
}

fn occurs_in(a: &TypeNode, types: &[TypeNode]) -> bool {
    types.iter().any(|t| occurs_in_type(a, t))
}

fn fresh_copy(
    node: &TypeNode,
    mappings: &mut HashMap<*const RefCell<TypeNodeData>, TypeNode>,
    non_generic: &[TypeNode],
) -> TypeNode {
    let (name, result, args) = {
        let d = node.borrow();
        (
            d.name.clone(),
            d.result_type.clone(),
            d.argument_types.clone(),
        )
    };

    if name.is_none() {
        if occurs_in(node, non_generic) {
            return Rc::clone(node);
        }
        let key = Rc::as_ptr(node);
        mappings.entry(key).or_insert_with(type_var);
        return Rc::clone(&mappings[&key]);
    }

    let result_copy = result
        .as_ref()
        .map(|r| fresh_copy(r, mappings, non_generic));
    let arg_copies = args
        .iter()
        .map(|a| fresh_copy(a, mappings, non_generic))
        .collect();
    type_node(&name.unwrap(), arg_copies, result_copy)
}

fn unify(a: &TypeNode, b: &TypeNode) -> Result<(), String> {
    let a_name = a.borrow().name.clone();
    let b_name = b.borrow().name.clone();

    if a_name.is_none() {
        if Rc::ptr_eq(a, b) {
            return Err("Attempt to unify a type with itself.".into());
        }
        if occurs_in_type(a, b) {
            return Err("Recursive unification.".into());
        }
        let (new_name, new_result, new_args) = {
            let d = b.borrow();
            (
                d.name.clone(),
                d.result_type.clone(),
                d.argument_types.clone(),
            )
        };
        let mut d = a.borrow_mut();
        d.name = new_name;
        d.result_type = new_result;
        d.argument_types = new_args;
        Ok(())
    } else if b_name.is_none() {
        unify(b, a)
    } else {
        let (a_args, a_result) = {
            let d = a.borrow();
            (d.argument_types.clone(), d.result_type.clone())
        };
        let (b_args, b_result) = {
            let d = b.borrow();
            (d.argument_types.clone(), d.result_type.clone())
        };

        if a_name != b_name
            || a_args.len() != b_args.len()
            || a_result.is_none() != b_result.is_none()
        {
            return Err(format!("Type mismatch: {:?} vs {:?}", a_name, b_name));
        }

        for (aa, ba) in a_args.iter().zip(b_args.iter()) {
            unify(aa, ba)?;
        }
        if let (Some(ar), Some(br)) = (&a_result, &b_result) {
            unify(br, ar)?;
        }
        Ok(())
    }
}

// ── AST ──────────────────────────────────────────────────────────────────────

enum Node {
    Int(i32),
    Ident(String),
    Let {
        name: String,
        value: Box<Node>,
        body: Box<Node>,
    },
    Lambda {
        args: Vec<String>,
        body: Box<Node>,
    },
    Apply {
        func: Box<Node>,
        args: Vec<Node>,
    },
}

impl Node {
    fn find_type(
        &self,
        env: &HashMap<String, TypeNode>,
        non_generic: &[TypeNode],
    ) -> Result<TypeNode, String> {
        match self {
            Node::Int(_) => Ok(type_node("Integer", vec![], None)),

            Node::Ident(name) => {
                let t = env
                    .get(name)
                    .ok_or_else(|| format!("Undefined identifier: {name}"))?;
                Ok(fresh_copy(t, &mut HashMap::new(), non_generic))
            }

            Node::Let { name, value, body } => {
                if env.contains_key(name) {
                    return Err(format!("Name {name} is already bound."));
                }
                let mut new_env = env.clone();
                new_env.insert(name.clone(), value.find_type(env, non_generic)?);
                body.find_type(&new_env, non_generic)
            }

            Node::Lambda { args, body } => {
                let arg_types: Vec<(String, TypeNode)> =
                    args.iter().map(|a| (a.clone(), type_var())).collect();

                let mut new_env = env.clone();
                let mut new_ng = non_generic.to_vec();
                for (name, t) in &arg_types {
                    new_env.insert(name.clone(), Rc::clone(t));
                    new_ng.push(Rc::clone(t));
                }

                let result = body.find_type(&new_env, &new_ng)?;
                let arg_tn: Vec<TypeNode> = arg_types.iter().map(|(_, t)| Rc::clone(t)).collect();
                Ok(type_node("lambda", arg_tn, Some(result)))
            }

            Node::Apply { func, args } => {
                let result = type_var();
                let arg_types: Vec<TypeNode> = args
                    .iter()
                    .map(|a| a.find_type(env, non_generic))
                    .collect::<Result<_, _>>()?;
                let func_type = func.find_type(env, non_generic)?;
                let call_type = type_node("lambda", arg_types, Some(Rc::clone(&result)));
                unify(&call_type, &func_type)?;
                Ok(result)
            }
        }
    }
}

impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Node::Int(v) => write!(f, "{v}"),
            Node::Ident(n) => write!(f, "{n}"),
            Node::Let { name, value, body } => write!(f, "let {name} = {value} in {body}"),
            Node::Lambda { args, body } => write!(f, "\\{} -> {body}", args.join(" ")),
            Node::Apply { func, args } => {
                let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
                write!(f, "({func} {})", args.join(" "))
            }
        }
    }
}

// ── Type display ─────────────────────────────────────────────────────────────

struct TypeDisplay<'a>(&'a TypeNode);

impl fmt::Display for TypeDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.0.borrow();
        match &d.name {
            None => write!(f, "'{:x}", Rc::as_ptr(self.0) as usize & 0xfff),
            Some(n) if n == "lambda" => {
                let args: Vec<String> = d
                    .argument_types
                    .iter()
                    .map(|a| TypeDisplay(a).to_string())
                    .collect();
                let ret = d
                    .result_type
                    .as_ref()
                    .map(|r| TypeDisplay(r).to_string())
                    .unwrap_or_default();
                write!(f, "({}) -> {}", args.join(", "), ret)
            }
            Some(n) if d.argument_types.is_empty() => write!(f, "{n}"),
            Some(n) => {
                let args: Vec<String> = d
                    .argument_types
                    .iter()
                    .map(|a| TypeDisplay(a).to_string())
                    .collect();
                write!(f, "{n}<{}>", args.join(", "))
            }
        }
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

fn main() {
    let programs: Vec<Node> = vec![
        // \f -> 5
        Node::Lambda {
            args: vec!["f".into()],
            body: Box::new(Node::Int(5)),
        },
        // let five = 5 in let g = \f -> f in g five
        Node::Let {
            name: "five".into(),
            value: Box::new(Node::Int(5)),
            body: Box::new(Node::Let {
                name: "g".into(),
                value: Box::new(Node::Lambda {
                    args: vec!["f".into()],
                    body: Box::new(Node::Ident("f".into())),
                }),
                body: Box::new(Node::Apply {
                    func: Box::new(Node::Ident("g".into())),
                    args: vec![Node::Ident("five".into())],
                }),
            }),
        },
    ];

    for program in &programs {
        println!("Program: {program}");
        match program.find_type(&HashMap::new(), &[]) {
            Ok(t) => println!("Type:    {}", TypeDisplay(&t)),
            Err(e) => println!("Error:   {e}"),
        }
        println!();
    }
}
