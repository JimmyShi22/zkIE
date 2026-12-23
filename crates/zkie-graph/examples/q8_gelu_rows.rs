fn main(){
 let mut xs:Vec<i64>=(-4096..=4096).collect();xs.extend([-(1<<30),(1<<30)]);
 let count=xs.len();while xs.len()%256!=0{xs.push(0);}
 for chunk in xs.chunks(256){let w=zkie_graph::q8_gelu_research::prepare(chunk).unwrap();
  for (&x,&y) in chunk.iter().zip(&w.output){println!("{x} {y}");}}
 eprintln!("valid_rows={count}");
}
